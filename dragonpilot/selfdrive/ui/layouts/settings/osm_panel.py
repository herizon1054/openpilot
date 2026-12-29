"""dp - 「OSM/E2E」設定頁（tici / tizi），從縱向混合模式 (LBM) 開關旁邊的按鈕開啟。

上半：動態 E2E（OSM）的開關與選項（dragonpilot/settings/min-feat.lon.osm-e2e.py 的 "OSM/E2E" 分類，畫法沿用 DP 頁）
下半：圖資的下載、更新、刪除。繁體中文只列台灣，簡體中文只列中國大陸各省。狀態與動作見 osm_mapd/panel.py。
"""
import time
from collections.abc import Callable

import raylib_nb as rl

from dragonpilot.selfdrive.osm_mapd import panel
from dragonpilot.selfdrive.ui.layouts.settings.dragonpilot import OSM_SECTION, DragonpilotLayout
from dragonpilot.selfdrive.ui.lib.section_header import SectionHeader
from dragonpilot.system.ui.lib.multilang import multilang, tr
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.widgets import DialogResult, Widget
from openpilot.system.ui.widgets.button import Button, ButtonStyle
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.widgets.label import gui_label
from openpilot.system.ui.widgets.list_view import ListItem, ToggleAction, button_item
from openpilot.system.ui.widgets.toggle import WIDTH as TOGGLE_WIDTH

REFRESH_S = 1.0
MARGIN = 50
HEADER_HEIGHT = 130
BACK_WIDTH = 300
SIDE_BUTTON_WIDTH = 300
SIDE_BUTTON_HEIGHT = 100
SIDE_BUTTON_GAP = 40


class ToggleWithButtonAction(ToggleAction):
  """[按鈕] [開關]"""
  def __init__(self, button_text: str, button_callback: Callable[[], None], **kwargs):
    super().__init__(**kwargs)
    self._button = Button(button_text, button_callback, font_size=42, button_style=ButtonStyle.LIST_ACTION, border_radius=50, text_padding=0)

  def get_width_hint(self) -> float:
    return SIDE_BUTTON_WIDTH + SIDE_BUTTON_GAP + TOGGLE_WIDTH

  def set_touch_valid_callback(self, touch_callback: Callable[[], bool]) -> None:
    super().set_touch_valid_callback(touch_callback)
    self._button.set_touch_valid_callback(touch_callback)

  def _render(self, rect: rl.Rectangle) -> bool:
    self._button.render(rl.Rectangle(rect.x, rect.y + (rect.height - SIDE_BUTTON_HEIGHT) / 2, SIDE_BUTTON_WIDTH, SIDE_BUTTON_HEIGHT))
    return super()._render(rl.Rectangle(rect.x + rect.width - TOGGLE_WIDTH, rect.y, TOGGLE_WIDTH, rect.height))


def toggle_with_button_item(button_text: str, button_callback: Callable[[], None], title, description=None,
                            initial_state: bool = False, callback=None, enabled=True) -> ListItem[ToggleWithButtonAction]:
  action = ToggleWithButtonAction(button_text, button_callback, initial_state=initial_state, callback=callback, enabled=enabled)
  return ListItem(title=title, description=description, action_item=action)


class OsmLayout(DragonpilotLayout):
  def _shows_section(self, title) -> bool:
    return title == OSM_SECTION

  def _add_extra_items(self) -> None:
    self._refresh_map()
    self._toggles.pop(next(iter(self._toggles)))   # 分類標題：頁面上方已經有了

    check = button_item(lambda: tr("Map Update"), lambda: tr("Check"), lambda: tr("Checked automatically once a day. New versions are only installed while parked."),
                        callback=self._on_check, enabled=lambda: self._map.can_check)
    check.action_item.set_value(lambda: self._map.check_text)
    self._toggles["title_map"] = SectionHeader("OSM Map")
    self._toggles["btn_check"] = check
    for region in self._map.regions:
      self._toggles[f"btn_{region}"] = self._row(region)
    self._toggles["btn_delete_all"] = button_item(lambda: tr("Delete All Map Data"), lambda: tr("Delete"), callback=self._on_delete_all)

  @property
  def hint(self) -> str:
    return self._map.hint

  def _refresh_map(self) -> None:
    self._map_t = time.monotonic()
    self._map = panel.MapState(ui_state.params, multilang.language)
    self._rows = {row.region: row for row in self._map.rows()}

  def _row(self, region: str) -> ListItem:
    item = button_item(lambda: self._rows[region].name, lambda: self._rows[region].button, callback=lambda: self._on_region(region))
    item.action_item.set_value(lambda: self._rows[region].value)
    return item

  def _on_region(self, region: str) -> None:
    row = self._rows[region]
    if row.action == "delete":
      self._confirm(tr("Delete the map data of {}?").format(row.name), lambda: panel.set_region(ui_state.params, region, False))
    else:
      panel.set_region(ui_state.params, region, row.action == "download")
      self._refresh_map()

  def _on_check(self) -> None:
    panel.request_check(ui_state.params)
    self._refresh_map()

  def _on_delete_all(self) -> None:
    self._confirm(tr("Delete all map data?"), lambda: panel.delete_all(ui_state.params, multilang.language))

  def _confirm(self, text: str, action: Callable[[], None]) -> None:
    def done(result: DialogResult):
      if result == DialogResult.CONFIRM:
        action()
        self._refresh_map()
    gui_app.push_widget(ConfirmDialog(text, tr("Delete"), callback=done))

  def _render(self, rect) -> None:
    if multilang.language != self._lang:   # 換語言：地區清單不同，整頁重建
      self._refresh_visibility()
    if time.monotonic() - self._map_t > REFRESH_S:
      self._refresh_map()
    super()._render(rect)


class OsmPage(Widget):
  """整頁：上方標題列（含返回），下面是設定與圖資。"""
  def __init__(self):
    super().__init__()
    self.layout = self._child(OsmLayout())
    self._back = self._child(Button(lambda: tr("Back"), gui_app.pop_widget, font_size=50))

  def _render(self, rect: rl.Rectangle) -> None:
    rl.draw_rectangle_rec(rect, rl.BLACK)
    x, w = rect.x + MARGIN, rect.width - 2 * MARGIN
    title = OSM_SECTION + (f"  ({self.layout.hint})" if self.layout.hint else "")
    gui_label(rl.Rectangle(x, rect.y + 25, w - BACK_WIDTH - MARGIN, HEADER_HEIGHT - 25), title, 70, font_weight=FontWeight.BOLD)
    self._back.render(rl.Rectangle(x + w - BACK_WIDTH, rect.y + 25, BACK_WIDTH, HEADER_HEIGHT - 25))
    top = rect.y + HEADER_HEIGHT + 20
    self.layout.render(rl.Rectangle(x, top, w, rect.y + rect.height - top))


def open_osm_page() -> None:
  gui_app.push_widget(OsmPage())
