import math
import shutil
import threading
import time

import raylib_nb as rl
from dataclasses import dataclass
from openpilot.common.constants import CV
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus, ChestnutState
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from openpilot.selfdrive.ui.onroad.alert_renderer import ALERT_HEIGHTS, ALERT_MARGIN, AlertSize, get_alert  # dp
from dragonpilot.selfdrive.ui.onroad.osm_e2e_badge import EXP_ICON, OsmE2eBadge  # dp

# Constants
SET_SPEED_NA = 255
KM_TO_MILE = 0.621371
CRUISE_DISABLED_CHAR = '–'

# dp - perf info bar (ported from dplcc, replaces torque bar on tici)
PERF_FONT_SIZE = 50
PERF_PADDING = 14
PERF_MARGIN_BOTTOM = 0
PERF_BAR_HEIGHT = PERF_FONT_SIZE + 2 * PERF_PADDING  # the driver icon sits above it, see augmented_road_view.py
PERF_MIN_GAP = 16  # between the fields, below it the font gets smaller
PERF_BG_COLOR = rl.Color(0, 0, 0, 160)

# dp - eGPU (chestnut) HUD icon, right-middle (aligned with top-right badge
# column, inside content rect to stay clear of the right blinker/BSM strip).
# Color carries the state, same as the sidebar home-button icon (Candy0707
# sunnypilot): green ready/active, pulsing white loading, orange
# uncompiled/failed, hidden when disconnected. Always visible while attached.
EGPU_ICON_HEIGHT = 108       # 2x the previous 54px (matches native chestnut textures)


@dataclass(frozen=True)
class UIConfig:
  header_height: int = 300
  border_size: int = 30
  button_size: int = 192
  set_speed_width_metric: int = 200
  set_speed_width_imperial: int = 172
  set_speed_height: int = 204
  wheel_icon_size: int = 144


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

    # dp - top-right dragonpilot circular badge (display-only, matches dplcc ExpButton slot)
    self._dp_wheel_img = gui_app.texture(
      "../../../dragonpilot/selfdrive/assets/icons/chffr_wheel.png",
      UI_CONFIG.wheel_icon_size,
      UI_CONFIG.wheel_icon_size,
    )

    # dp - OSM/E2E labels; the badge turns into the experimental icon while they request E2E
    self._osm_e2e = OsmE2eBadge()
    self._exp_img = gui_app.texture(EXP_ICON, UI_CONFIG.wheel_icon_size, UI_CONFIG.wheel_icon_size)

    # dp - eGPU (chestnut) icon textures, 2x size (native resolution)
    self._egpu_imgs = {
      ChestnutState.LOADING: gui_app.texture("icons_mici/chestnut.png", 144, EGPU_ICON_HEIGHT),
      ChestnutState.READY: gui_app.texture("icons_mici/chestnut_green.png", 144, EGPU_ICON_HEIGHT),
      ChestnutState.ACTIVE: gui_app.texture("icons_mici/chestnut_green.png", 144, EGPU_ICON_HEIGHT),
      ChestnutState.UNCOMPILED: gui_app.texture("icons_mici/chestnut_orange.png", 184, EGPU_ICON_HEIGHT),
      ChestnutState.FAILED: gui_app.texture("icons_mici/chestnut_orange.png", 184, EGPU_ICON_HEIGHT),
    }

  def _update_state(self) -> None:
    """Update HUD state based on car state and controls state."""
    sm = ui_state.sm
    self._osm_e2e.update()  # dp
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

    # dp - top-right dragonpilot badge and right-middle eGPU (chestnut) status icon
    self._draw_dp_logo(rect)
    self._draw_egpu_icon(rect)
    self._draw_osm_e2e(rect)

    # dp - perf info bar instead of torque bar (dplcc)
    self._draw_performance_info(rect)

  def _draw_dp_logo(self, rect: rl.Rectangle) -> None:
    """Draw the top-right dragonpilot circular badge (display-only)."""
    center_x = int(rect.x + rect.width - UI_CONFIG.border_size - UI_CONFIG.button_size / 2)
    center_y = int(rect.y + UI_CONFIG.border_size + UI_CONFIG.button_size / 2)
    rl.draw_circle(center_x, center_y, UI_CONFIG.button_size / 2, COLORS.BLACK_TRANSLUCENT)
    img = self._exp_img if self._osm_e2e.e2e else self._dp_wheel_img
    pos = rl.Vector2(center_x - img.width / 2, center_y - img.height / 2)
    rl.draw_texture_ex(img, pos, 0.0, 1.0, COLORS.WHITE)

  def _draw_osm_e2e(self, rect: rl.Rectangle) -> None:
    """Left middle: between the MAX box and the driver icon, or the alert when one is shown."""
    alert = get_alert(ui_state.sm)
    if alert and alert.size == AlertSize.full:
      return
    top = rect.y + 45 + UI_CONFIG.set_speed_height + 20
    bottom = rect.y + rect.height - UI_CONFIG.border_size - UI_CONFIG.button_size - PERF_BAR_HEIGHT - PERF_MARGIN_BOTTOM - 20
    if alert:
      bottom = min(bottom, rect.y + rect.height - ALERT_HEIGHTS.get(alert.size, rect.height) + ALERT_MARGIN - 20)
    self._osm_e2e.draw_two_lines(rect.x + 46, top, bottom, 200, 42)

  def _draw_egpu_icon(self, rect: rl.Rectangle) -> None:
    # dp - color = state, same mapping as the sidebar home-button icon
    state = ui_state.chestnut_state
    img = self._egpu_imgs.get(state)
    if img is None:  # disconnected
      return
    opacity = 0.35 + 0.65 * (0.5 - 0.5 * math.cos(rl.get_time() * 6.0)) if state == ChestnutState.LOADING else 1.0
    badge_center_x = rect.x + rect.width - UI_CONFIG.border_size - UI_CONFIG.button_size / 2
    y = rect.y + (rect.height - img.height) / 2
    pos = rl.Vector2(badge_center_x - img.width / 2, y)
    rl.draw_texture_ex(img, pos, 0.0, 1.0, rl.Color(255, 255, 255, int(255 * opacity)))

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

  def _draw_performance_info(self, rect: rl.Rectangle) -> None:
    if rect.width <= 0 or rect.height <= 0:
      return
    stats = self._get_perf_stats()
    # label, value, a usual value: a field is at least as wide as that, so the others do not move with every digit
    items = [
      (tr('Lead Dist'), self.lead_dist, "88m"),
      (tr('CPU Temp'), stats.get('cpu_temp', '-'), "88°C"),
      (tr('Memory'), stats.get('mem_usage', '-'), "88%"),
      (tr('Disk Free'), stats.get('disk_free', '-'), "88G"),
      (tr('Steering Angle'), f"{self.steering_angle_deg:.0f}°", "-8°"),
    ]
    bar_width = max(rect.width - 20, 0)
    bar_height = PERF_BAR_HEIGHT
    bar_x = rect.x + (rect.width - bar_width) / 2
    bar_y = rect.y + rect.height - bar_height - PERF_MARGIN_BOTTOM
    if bar_y < rect.y + PERF_MARGIN_BOTTOM:
      bar_y = rect.y + PERF_MARGIN_BOTTOM
    rl.draw_rectangle_rounded(rl.Rectangle(bar_x, bar_y, bar_width, bar_height), 0.2, 8, PERF_BG_COLOR)

    def widths(size: int) -> list[float]:
      return [max(measure_text_cached(self._perf_font, f"{label} {v}", size).x for v in (value, usual)) for label, value, usual in items]

    # the same gap between all fields and at both ends
    font_size = PERF_FONT_SIZE
    field_widths = widths(font_size)
    room = bar_width - PERF_MIN_GAP * (len(items) + 1)
    if 0 < room < sum(field_widths):
      font_size = max(int(font_size * room / sum(field_widths)), 1)
      field_widths = widths(font_size)
    gap = (bar_width - sum(field_widths)) / (len(items) + 1)
    text_y = bar_y + (bar_height - font_size) / 2
    cursor_x = bar_x + gap
    for i, ((label, value, _), field_width) in enumerate(zip(items, field_widths, strict=True)):
      text = f"{label} {value}"
      text_x = cursor_x + (field_width - measure_text_cached(self._perf_font, text, font_size).x) / 2
      text_color = rl.Color(255, 188, 0, 200) if i == 0 and self.lead_dist != "-" and self.lead_dist_raw < 15.0 else rl.WHITE
      rl.draw_text_ex(self._perf_font, text, rl.Vector2(text_x, text_y), font_size, 0, text_color)
      cursor_x += field_width + gap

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
      return f"{int(free_gb)}G" if free_gb >= 1.0 else f"{free_gb * 1024:.0f}MB"
    except Exception:
      return "-"
