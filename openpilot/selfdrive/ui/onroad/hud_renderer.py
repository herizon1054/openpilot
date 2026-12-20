import math
import shutil
import threading
import time

import raylib_nb as rl
from dataclasses import dataclass
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus, ChestnutState
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from dragonpilot.selfdrive.ui.lib.egpu_status import chestnut_hud_label  # dp

# Constants
SET_SPEED_NA = 255
KM_TO_MILE = 0.621371
CRUISE_DISABLED_CHAR = '–'

# dp - perf info bar (ported from dplcc, replaces torque bar on tici)
PERF_FONT_SIZE = 44
PERF_PADDING = 14
PERF_MARGIN_BOTTOM = 0
PERF_BG_COLOR = rl.Color(0, 0, 0, 160)

# dp - eGPU (chestnut) HUD icon, same logic as the mici HUD _draw_model_source
# (cf. Candy0707 update / moumou758 XL-devtest): green while the big model is
# active, pulsing white while loading, orange when unbuilt/failed; loading
# stays up, other states fade out after EGPU_ICON_PERSISTENCE seconds.
EGPU_ICON_PERSISTENCE = 2.5  # seconds, matches mici SET_SPEED_PERSISTENCE
EGPU_ICON_HEIGHT = 54        # mici HUD is 36px on the small screen; tici/tizi scale up


@dataclass(frozen=True)
class UIConfig:
  header_height: int = 300
  set_speed_width_metric: int = 200
  set_speed_width_imperial: int = 172
  set_speed_height: int = 204


@dataclass(frozen=True)
class FontSizes:
  current_speed: int = 176
  speed_unit: int = 66
  max_speed: int = 40
  set_speed: int = 90


@dataclass(frozen=True)
class Colors:
  WHITE = rl.WHITE
  DISENGAGED = rl.Color(145, 155, 149, 255)
  OVERRIDE = rl.Color(145, 155, 149, 255)  # Added
  ENGAGED = rl.Color(128, 216, 166, 255)
  GREY = rl.Color(166, 166, 166, 255)
  DARK_GREY = rl.Color(114, 114, 114, 255)
  BLACK_TRANSLUCENT = rl.Color(0, 0, 0, 166)
  WHITE_TRANSLUCENT = rl.Color(255, 255, 255, 200)
  BORDER_TRANSLUCENT = rl.Color(255, 255, 255, 75)
  HEADER_GRADIENT_START = rl.Color(0, 0, 0, 114)
  HEADER_GRADIENT_END = rl.BLANK


UI_CONFIG = UIConfig()
FONT_SIZES = FontSizes()
COLORS = Colors()


class HudRenderer(Widget):
  def __init__(self):
    super().__init__()
    """Initialize the HUD renderer."""
    self.is_cruise_set: bool = False
    self.is_cruise_available: bool = True
    self.set_speed: float = SET_SPEED_NA
    self.speed: float = 0.0
    self.v_ego_cluster_seen: bool = False

    self._font_semi_bold: rl.Font = gui_app.font(FontWeight.SEMI_BOLD)
    self._font_bold: rl.Font = gui_app.font(FontWeight.BOLD)
    self._font_medium: rl.Font = gui_app.font(FontWeight.MEDIUM)

    self.lead_dist: str = "-"
    self.lead_dist_raw: float = 0.0
    self.steering_angle_deg: float = 0.0
    self._perf_font = gui_app.font(FontWeight.MEDIUM)
    self._perf_stats: dict[str, str] = {"cpu_temp": "-", "mem_usage": "-", "disk_free": "-"}
    self._perf_lock = threading.Lock()
    self._perf_running = True
    self._perf_thread = threading.Thread(target=self._perf_update_loop, daemon=True)
    self._perf_thread.start()

    # dp - eGPU (chestnut) icon textures, mici HUD proportions scaled to tici/tizi
    self._egpu_imgs = {
      ChestnutState.LOADING: gui_app.texture("icons_mici/chestnut.png", 72, EGPU_ICON_HEIGHT),
      ChestnutState.ACTIVE: gui_app.texture("icons_mici/chestnut_green.png", 72, EGPU_ICON_HEIGHT),
      ChestnutState.UNCOMPILED: gui_app.texture("icons_mici/chestnut_orange.png", 92, EGPU_ICON_HEIGHT),
      ChestnutState.FAILED: gui_app.texture("icons_mici/chestnut_orange.png", 92, EGPU_ICON_HEIGHT),
    }
    self._egpu_icon_state: ChestnutState | None = None
    self._egpu_fade_time: float = 0
    self._egpu_alpha_filter = FirstOrderFilter(0.0, 0.1, 1 / gui_app.target_fps)
    self._egpu_engaged = False

  def _update_state(self) -> None:
    """Update HUD state based on car state and controls state."""
    sm = ui_state.sm
    if not ui_state.received_since_started("carState"):
      self.is_cruise_set = False
      self.set_speed = SET_SPEED_NA
      self.speed = 0.0
      return

    car_state = sm['carState']
    self.steering_angle_deg = car_state.steeringAngleDeg
    radar_state = sm['radarState']
    if radar_state.leadOne.present:
      self.lead_dist_raw = radar_state.leadOne.dRel
      self.lead_dist = f"{self.lead_dist_raw:.0f}m"
    else:
      self.lead_dist_raw = 0.0
      self.lead_dist = "-"

    self.set_speed = car_state.vCruiseCluster
    self.is_cruise_set = 0 < self.set_speed < SET_SPEED_NA
    self.is_cruise_available = self.set_speed != -1

    if self.is_cruise_set and not ui_state.is_metric:
      self.set_speed *= KM_TO_MILE

    v_ego_cluster = car_state.vEgoCluster
    self.v_ego_cluster_seen = self.v_ego_cluster_seen or v_ego_cluster != 0.0
    v_ego = v_ego_cluster if self.v_ego_cluster_seen else car_state.vEgo
    speed_conversion = CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH
    self.speed = max(0.0, v_ego * speed_conversion)

  def _render(self, rect: rl.Rectangle) -> None:
    """Render HUD elements to the screen."""
    # Draw the header background
    rl.draw_rectangle_gradient_v(
      int(rect.x),
      int(rect.y),
      int(rect.width),
      UI_CONFIG.header_height,
      COLORS.HEADER_GRADIENT_START,
      COLORS.HEADER_GRADIENT_END,
    )

    if self.is_cruise_available:
      self._draw_set_speed(rect)

    self._draw_current_speed(rect)

    # dp - perf info bar instead of torque bar (dplcc)
    self._draw_performance_info(rect)

    # dp - eGPU (chestnut) status icon, bottom-left above the perf bar
    self._draw_egpu_icon(rect)

  def _draw_egpu_icon(self, rect: rl.Rectangle) -> None:
    # dp - mirror mici HUD _draw_model_source: only loading/active/unbuilt/failed
    # draw anything; READY and DISCONNECTED stay hidden onroad (the border
    # corners and the offroad sidebar already carry those).
    state = ui_state.chestnut_state
    engaged = ui_state.status == UIStatus.ENGAGED
    if engaged != self._egpu_engaged:
      self._egpu_fade_time = rl.get_time() if engaged else 0
    self._egpu_engaged = engaged

    img = self._egpu_imgs.get(state)
    if img is None:
      self._egpu_icon_state = None
      self._egpu_alpha_filter.update(False)
      return

    if state != self._egpu_icon_state:
      self._egpu_fade_time = rl.get_time()
      self._egpu_icon_state = state

    loading = state == ChestnutState.LOADING
    visible = loading or rl.get_time() - self._egpu_fade_time < EGPU_ICON_PERSISTENCE
    alpha = self._egpu_alpha_filter.update(visible)
    if alpha < 1e-2:
      return

    opacity = 0.35 + 0.65 * (0.5 - 0.5 * math.cos(rl.get_time() * 6.0)) if loading else 1.0
    perf_bar_height = PERF_FONT_SIZE + 2 * PERF_PADDING
    pos = rl.Vector2(rect.x + 24, rect.y + rect.height - perf_bar_height - 14 - img.height)
    rl.draw_texture_ex(img, pos, 0.0, 1.0, rl.Color(255, 255, 255, int(255 * opacity * alpha)))

  def _draw_set_speed(self, rect: rl.Rectangle) -> None:
    """Draw the MAX speed indicator box."""
    set_speed_width = UI_CONFIG.set_speed_width_metric if ui_state.is_metric else UI_CONFIG.set_speed_width_imperial
    x = rect.x + 60 + (UI_CONFIG.set_speed_width_imperial - set_speed_width) // 2
    y = rect.y + 45

    set_speed_rect = rl.Rectangle(x, y, set_speed_width, UI_CONFIG.set_speed_height)
    rl.draw_rectangle_rounded(set_speed_rect, 0.35, 10, COLORS.BLACK_TRANSLUCENT)
    rl.draw_rectangle_rounded_lines_ex(set_speed_rect, 0.35, 10, 6, COLORS.BORDER_TRANSLUCENT)

    max_color = COLORS.GREY
    set_speed_color = COLORS.DARK_GREY
    if self.is_cruise_set:
      set_speed_color = COLORS.WHITE
      if ui_state.status == UIStatus.ENGAGED:
        max_color = COLORS.ENGAGED
      elif ui_state.status == UIStatus.DISENGAGED:
        max_color = COLORS.DISENGAGED
      elif ui_state.status == UIStatus.OVERRIDE:
        max_color = COLORS.OVERRIDE

    max_text = tr("MAX")
    max_text_width = measure_text_cached(self._font_semi_bold, max_text, FONT_SIZES.max_speed).x
    rl.draw_text_ex(
      self._font_semi_bold,
      max_text,
      rl.Vector2(x + (set_speed_width - max_text_width) / 2, y + 27),
      FONT_SIZES.max_speed,
      0,
      max_color,
    )

    set_speed_text = CRUISE_DISABLED_CHAR if not self.is_cruise_set else str(round(self.set_speed))
    speed_text_width = measure_text_cached(self._font_bold, set_speed_text, FONT_SIZES.set_speed).x
    rl.draw_text_ex(
      self._font_bold,
      set_speed_text,
      rl.Vector2(x + (set_speed_width - speed_text_width) / 2, y + 77),
      FONT_SIZES.set_speed,
      0,
      set_speed_color,
    )

  def _draw_current_speed(self, rect: rl.Rectangle) -> None:
    """Draw the current vehicle speed and unit."""
    speed_text = str(round(self.speed))
    speed_text_size = measure_text_cached(self._font_bold, speed_text, FONT_SIZES.current_speed)
    speed_pos = rl.Vector2(rect.x + rect.width / 2 - speed_text_size.x / 2, 180 - speed_text_size.y / 2)
    rl.draw_text_ex(self._font_bold, speed_text, speed_pos, FONT_SIZES.current_speed, 0, COLORS.WHITE)

    unit_text = tr("km/h") if ui_state.is_metric else tr("mph")
    unit_text_size = measure_text_cached(self._font_medium, unit_text, FONT_SIZES.speed_unit)
    unit_pos = rl.Vector2(rect.x + rect.width / 2 - unit_text_size.x / 2, 290 - unit_text_size.y / 2)
    rl.draw_text_ex(self._font_medium, unit_text, unit_pos, FONT_SIZES.speed_unit, 0, COLORS.WHITE_TRANSLUCENT)

  def _egpu_perf_parts(self) -> list[tuple[str, rl.Color]]:
    # dp - moumou758 XL-devtest developer_ui EgpuElement, adapted: personality
    # dot + eGPU status label, colored by state. Their model-bundle name and
    # chestnutGpuState telemetry (temp/usage/power/fan) have no dp equivalent.
    label, severity = chestnut_hud_label(ui_state.chestnut_state.value)
    severity_color = {"good": rl.Color(0, 255, 0, 200), "warning": rl.Color(255, 188, 0, 200),
                      "danger": rl.RED, "muted": rl.Color(166, 166, 166, 255)}[severity]
    personality_color = {log.LongitudinalPersonality.aggressive: rl.Color(206, 120, 236, 255),
                         log.LongitudinalPersonality.standard: rl.WHITE,
                         log.LongitudinalPersonality.relaxed: rl.Color(0, 255, 0, 200)}.get(ui_state.personality, rl.WHITE)
    return [("● ", personality_color), ("eGPU ", rl.WHITE), (label, severity_color)]

  def _draw_performance_info(self, rect: rl.Rectangle) -> None:
    if rect.width <= 0 or rect.height <= 0:
      return
    stats = self._get_perf_stats()
    lead_color = rl.Color(255, 188, 0, 200) if self.lead_dist != "-" and self.lead_dist_raw < 15.0 else rl.WHITE
    # each item is a list of (text, color) parts, drawn left to right
    items: list[list[tuple[str, rl.Color]]] = [
      self._egpu_perf_parts(),
      [(f"{tr('Lead Dist')} {self.lead_dist}", lead_color)],
      [(f"{tr('CPU Temp')} {stats.get('cpu_temp', '-')}", rl.WHITE)],
      [(f"{tr('Memory')} {stats.get('mem_usage', '-')}", rl.WHITE)],
      [(f"{tr('Disk Free')} {stats.get('disk_free', '-')}", rl.WHITE)],
      [(f"{tr('Steering Angle')} {self.steering_angle_deg:.0f}°", rl.WHITE)],
    ]
    widths = [sum(measure_text_cached(self._perf_font, text, PERF_FONT_SIZE).x for text, _ in parts) for parts in items]
    bar_width = max(rect.width - 20, 0)
    bar_height = PERF_FONT_SIZE + 2 * PERF_PADDING
    bar_x = rect.x + (rect.width - bar_width) / 2
    bar_y = rect.y + rect.height - bar_height - PERF_MARGIN_BOTTOM
    if bar_y < rect.y + PERF_MARGIN_BOTTOM:
      bar_y = rect.y + PERF_MARGIN_BOTTOM
    rl.draw_rectangle_rounded(rl.Rectangle(bar_x, bar_y, bar_width, bar_height), 0.2, 8, PERF_BG_COLOR)
    slot_width = bar_width / len(items)
    text_y = bar_y + PERF_PADDING
    for i, (parts, width) in enumerate(zip(items, widths)):
      cursor_x = bar_x + (i * slot_width) + (slot_width - width) / 2
      for text, color in parts:
        rl.draw_text_ex(self._perf_font, text, rl.Vector2(cursor_x, text_y), PERF_FONT_SIZE, 0, color)
        cursor_x += measure_text_cached(self._perf_font, text, PERF_FONT_SIZE).x

  def _get_perf_stats(self) -> dict[str, str]:
    with self._perf_lock:
      return dict(self._perf_stats)

  def _perf_update_loop(self) -> None:
    while self._perf_running:
      stats = {"cpu_temp": self._read_cpu_temp(), "mem_usage": self._read_mem_usage(), "disk_free": self._read_disk_free()}
      with self._perf_lock:
        self._perf_stats.update(stats)
      for _ in range(10):
        if not self._perf_running:
          return
        time.sleep(0.1)

  @staticmethod
  def _read_cpu_temp() -> str:
    try:
      with open("/sys/class/thermal/thermal_zone0/temp") as f:
        return f"{int(f.read().strip()) / 1000.0:.0f}°C"
    except Exception:
      return "-"

  @staticmethod
  def _read_mem_usage() -> str:
    try:
      total_kb = available_kb = None
      with open("/proc/meminfo") as f:
        for line in f:
          if line.startswith("MemTotal:"):
            total_kb = float(line.split()[1])
          elif line.startswith("MemAvailable:"):
            available_kb = float(line.split()[1])
          if total_kb is not None and available_kb is not None:
            break
      if total_kb and available_kb:
        return f"{min(max((total_kb - available_kb) / total_kb * 100.0, 0.0), 100.0):.0f}%"
    except Exception:
      pass
    return "-"

  @staticmethod
  def _read_disk_free() -> str:
    try:
      free_gb = shutil.disk_usage("/data").free / (1024 ** 3)
      return f"{free_gb:.1f}G" if free_gb >= 1.0 else f"{free_gb * 1024:.0f}MB"
    except Exception:
      return "-"
