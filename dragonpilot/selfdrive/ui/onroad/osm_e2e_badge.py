"""dp - 道路畫面左側中央的 OSM/E2E 標籤（TICI / TIZI 與 MICI 共用），同 opview 的 osm_exp_badge.dart。

由上往下：號誌（或路口、平交道）、測速、彎道，各附距離，前方有東西才出現；要求 E2E 的那一個加橘框。
只讀 longitudinalPlanExt.osmE2e 來畫，不影響控制。和 opview 的差異：沒有「comma 已收到」的圓點（判斷就在 comma 上）；
橘框和實驗模式圖示只在真的會作用時才出現（op 縱向接合中、LBM 有開）。
"""
import raylib_nb as rl

from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from dragonpilot.system.ui.lib.multilang import tr

EXP_ICON = "../../../dragonpilot/selfdrive/assets/icons/experimental.png"   # 同 opview，openpilot 原本的實驗模式圖示
PASSED_M = -20.0       # 通過後還顯示這麼遠
CAM_AHEAD_M = 700.0    # 測速照相在這之內才顯示

BG = rl.Color(0, 0, 0, 0xB3)
ORANGE = rl.Color(0xFF, 0x9F, 0x0A, 0xFF)

Label = tuple[str, str, bool]   # 種類、距離、是否加橘框


def osm_labels(osm, controlling: bool) -> list[Label]:
  out: list[Label] = []
  if osm.targetM >= PASSED_M and osm.kind:
    name = {"junction": tr("Junction"), "rail": tr("Rail Crossing")}.get(osm.kind, tr("Signal"))
    out.append((name, f"{osm.targetM:.0f} m", controlling and osm.reason == "on"))
  if PASSED_M <= osm.camM <= CAM_AHEAD_M and osm.camLimitKph > 0:
    out.append((tr("Camera"), f"{osm.camM:.0f} m", controlling and osm.camActive))
  if osm.curveM >= PASSED_M:
    out.append((tr("Curve"), f"{osm.curveM:.0f} m", controlling and osm.curveActive))
  return out


class OsmE2eBadge:
  def __init__(self):
    self.labels: list[Label] = []
    self.e2e = False          # 正在切 E2E：圖示換成實驗模式
    self._lbm = False
    self._lbm_t: float | None = None
    self._font = gui_app.font(FontWeight.SEMI_BOLD)

  def update(self) -> None:
    sm = ui_state.sm
    self.labels, self.e2e = [], False
    if not ui_state.received_since_started("longitudinalPlanExt") or not sm.alive["longitudinalPlanExt"]:
      return
    osm = sm["longitudinalPlanExt"].osmE2e
    if osm.reason in ("", "off"):
      return
    if self._lbm_t != ui_state.started_time:   # LBM 重新上路才生效，每趟讀一次
      self._lbm_t = ui_state.started_time
      self._lbm = ui_state.params.get_bool("dp_lon_lbm")
    # 只開 ALKA（沒開巡航）也標示：此時只是提示會在哪裡切 E2E，油門煞車仍由駕駛控制（2026-12-29 使用者指定）
    engaged = sm["selfdriveState"].enabled or sm["controlsStateExt"].alkaArmed
    controlling = self._lbm and ui_state.has_longitudinal_control and engaged
    self.labels = osm_labels(osm, controlling)
    self.e2e = controlling and osm.active

  def draw_two_lines(self, x: float, top: float, bottom: float, width: int, font_size: int) -> None:
    """TICI / TIZI：第一行種類、第二行距離，在 top～bottom 之間置中；放不下的不畫。"""
    line, pad, gap = font_size + 4, 8, 12
    h = 2 * line + 2 * pad
    labels = self.labels[:max(int((bottom - top + gap) // (h + gap)), 0)]
    y = top + (bottom - top - len(labels) * (h + gap) + gap) / 2
    for name, dist, e2e in labels:
      self._box(rl.Rectangle(x, y, width, h), 0.3, 5, e2e, 1.0)
      for i, text in enumerate((name, dist)):
        tx = x + (width - measure_text_cached(self._font, text, font_size).x) / 2
        rl.draw_text_ex(self._font, text, rl.Vector2(tx, y + pad + i * line), font_size, 0, rl.WHITE)
      y += h + gap

  def draw_one_line(self, x: float, top: float, bottom: float, font_size: int, alpha: float) -> None:
    """MICI：畫面矮，種類和距離放同一行。"""
    if alpha < 1e-2 or not self.labels:
      return
    pad, gap = 10, 6
    h = font_size + 8
    y = top + (bottom - top - len(self.labels) * (h + gap) + gap) / 2
    for name, dist, e2e in self.labels:
      text = f"{name} {dist}"
      size = measure_text_cached(self._font, text, font_size)
      self._box(rl.Rectangle(x, y, size.x + 2 * pad, h), 0.5, 2, e2e, alpha)
      rl.draw_text_ex(self._font, text, rl.Vector2(x + pad, y + (h - size.y) / 2), font_size, 0, rl.Color(255, 255, 255, round(255 * alpha)))
      y += h + gap

  @staticmethod
  def _box(rect: rl.Rectangle, roundness: float, border: int, e2e: bool, alpha: float) -> None:
    rl.draw_rectangle_rounded(rect, roundness, 10, rl.Color(BG.r, BG.g, BG.b, round(BG.a * alpha)))
    if e2e:
      rl.draw_rectangle_rounded_lines_ex(rect, roundness, 10, border, rl.Color(ORANGE.r, ORANGE.g, ORANGE.b, round(255 * alpha)))
