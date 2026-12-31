"""dp - 「OSM/E2E」設定頁（tici / tizi），從縱向混合模式 (LBM) 開關旁邊的按鈕開啟。

上半：動態 E2E（OSM）的開關與選項（dragonpilot/settings/min-feat.lon.osm-e2e.py 的 "OSM/E2E" 分類，畫法沿用 DP 頁）
下半：圖資的下載、更新、刪除。繁體中文只列台灣，簡體中文只列中國大陸各省。狀態與動作見 osm_mapd/panel.py。
"""
import time
from collections.abc import Callable

import raylib_nb as rl

from dragonpilot.selfdrive.osm_mapd import panel
from dragonpilot.selfdrive.ui.layouts.settings.dragonpilot import OSM_SECTION, PARAMS, DragonpilotLayout
from dragonpilot.selfdrive.ui.lib.section_header import SectionHeader
from dragonpilot.system.ui.lib.multilang import multilang, tr
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import DialogResult, Widget
from openpilot.system.ui.widgets.button import Button, ButtonStyle
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.widgets.label import gui_label
from openpilot.system.ui.widgets.list_view import (
  ITEM_BASE_HEIGHT,
  ITEM_PADDING,
  ITEM_TEXT_FONT_SIZE,
  ITEM_TEXT_VALUE_COLOR,
  ListItem,
  ToggleAction,
  button_item,
  text_item,
)
from openpilot.system.ui.widgets.scroller_tici import LINE_COLOR, LINE_PADDING, Scroller
from openpilot.system.ui.widgets.toggle import WIDTH as TOGGLE_WIDTH

REFRESH_S = 1.0
REGIONS_EVERY = 5          # 地區開關每幾次刷新才重讀（自己按的會立刻更新，這裡是等 dashy 改的）
MARGIN = 50
HEADER_HEIGHT = 130
BACK_WIDTH = 300
SIDE_BUTTON_WIDTH = 400
SIDE_BUTTON_HEIGHT = 100
SIDE_BUTTON_GAP = 40
TITLE_NOTE_FONT_SIZE = 34
TITLE_NOTE_GAP = 16


class ToggleWithButtonAction(ToggleAction):
  """[按鈕] [開關]"""
  def __init__(self, button_text: str | Callable[[], str], button_callback: Callable[[], None], **kwargs):
    super().__init__(**kwargs)
    self._button = Button(button_text, button_callback, font_size=42, font_weight=FontWeight.BOLD, button_style=ButtonStyle.PRIMARY, border_radius=50, text_padding=0)

  def get_width_hint(self) -> float:
    return SIDE_BUTTON_WIDTH + SIDE_BUTTON_GAP + TOGGLE_WIDTH

  def set_touch_valid_callback(self, touch_callback: Callable[[], bool]) -> None:
    super().set_touch_valid_callback(touch_callback)
    self._button.set_touch_valid_callback(touch_callback)

  def _render(self, rect: rl.Rectangle) -> bool:
    self._button.render(rl.Rectangle(rect.x, rect.y + (rect.height - SIDE_BUTTON_HEIGHT) / 2, SIDE_BUTTON_WIDTH, SIDE_BUTTON_HEIGHT))
    return super()._render(rl.Rectangle(rect.x + rect.width - TOGGLE_WIDTH, rect.y, TOGGLE_WIDTH, rect.height))


class NotedListItem(ListItem):
  """標題後面接一段灰色小字"""
  def __init__(self, *args, title_note: str | Callable[[], str] | None = None, **kwargs):
    super().__init__(*args, **kwargs)
    self._title_note = title_note

  def _render(self, rect):
    super()._render(rect)
    note = self._title_note() if callable(self._title_note) else self._title_note
    if not note or not self.is_visible:
      return
    title_size = measure_text_cached(self._font, self.title, ITEM_TEXT_FONT_SIZE)
    note_size = measure_text_cached(self._font, note, TITLE_NOTE_FONT_SIZE)
    # 和標題文字底部大致對齊
    y = self._rect.y + (ITEM_BASE_HEIGHT + title_size.y) / 2 - note_size.y - (title_size.y - note_size.y) * 0.2
    rl.draw_text_ex(self._font, note, rl.Vector2(self._rect.x + ITEM_PADDING + title_size.x + TITLE_NOTE_GAP, y), TITLE_NOTE_FONT_SIZE, 0, ITEM_TEXT_VALUE_COLOR)


def toggle_with_button_item(button_text: str | Callable[[], str], button_callback: Callable[[], None], title, description=None,
                            initial_state: bool = False, callback=None, enabled=True, title_note=None) -> ListItem[ToggleWithButtonAction]:
  action = ToggleWithButtonAction(button_text, button_callback, initial_state=initial_state, callback=callback, enabled=enabled)
  return NotedListItem(title=title, description=description, action_item=action, title_note=title_note)


class ListScroller(Scroller):
  """跳過離畫面一個螢幕以上的列（簡體有 31 個省份）。留一個螢幕的餘裕：手指拖動時，按下去的那一列不會中途停止處理觸控。"""
  def _render(self, _):
    items = [item for item in self._items if item.is_visible]
    scroll = self.scroll_panel.update(self._rect, rl.Rectangle(0, 0, self._rect.width, sum(item.rect.height for item in items)))
    r = self._rect
    rl.begin_scissor_mode(int(r.x), int(r.y), int(r.width), int(r.height))
    y = r.y + scroll
    for i, item in enumerate(items):
      h = item.rect.height
      if y + h > r.y - r.height and y < r.y + 2 * r.height:
        item.set_position(r.x, y)
        item.set_parent_rect(r)
        item.render()
        if i and r.y <= y <= r.y + r.height:
          rl.draw_line(int(r.x) + LINE_PADDING, int(y), int(r.x + r.width) - LINE_PADDING, int(y), LINE_COLOR)
      y += h
    rl.end_scissor_mode()


class OsmLayout(DragonpilotLayout):
  def _make_scroller(self, items):
    return ListScroller(items)

  def _shows_section(self, title) -> bool:
    return title == OSM_SECTION

  def _add_extra_items(self) -> None:
    self._refresh_map()
    self._toggles.pop(next(iter(self._toggles)))   # 分類標題：頁面上方已經有了

    check = button_item(lambda: tr("Map Update"), lambda: tr("Check"), lambda: tr("Checked automatically once a day. New versions are only installed while parked."),
                        callback=self._on_check, enabled=lambda: self._map.can_check)
    check.action_item.set_value(lambda: self._map.check_text)
    self._toggles["txt_gps"] = text_item(lambda: tr("GPS Status"), lambda: self._map.gps_text, (lambda: self._map.gps_description) if self._map.gps_description else None)
    self._toggles["title_map"] = SectionHeader("OSM Map")
    self._toggles["btn_check"] = check
    for region in self._map.regions:
      self._toggles[f"btn_{region}"] = self._row(region)
    self._toggles["btn_delete_all"] = button_item(lambda: tr("Delete All Map Data"), lambda: tr("Delete"), callback=self._on_delete_all)

  @property
  def hint(self) -> str:
    return self._map.hint

  def _refresh_map(self, full: bool = True) -> None:
    self._map_t = time.monotonic()
    self._map_n = 0 if full else self._map_n + 1
    old = getattr(self, "_map", None)
    self._map = panel.MapState(PARAMS, multilang.language, None if full or old is None else old.on)
    self._rows = {row.region: row for row in self._map.rows()}

  def _row(self, region: str) -> ListItem:
    item = button_item(lambda: self._rows[region].name, lambda: self._rows[region].button, callback=lambda: self._on_region(region))
    item.action_item.set_value(lambda: self._rows[region].value)
    return item

  def _on_region(self, region: str) -> None:
    row = self._rows[region]
    if row.action == "delete":
      self._confirm(tr("Delete the map data of {}?").format(row.name), lambda: panel.set_region(PARAMS, region, False))
    else:
      panel.set_region(PARAMS, region, row.action == "download")
      self._refresh_map()

  def _on_check(self) -> None:
    panel.request_check(PARAMS)
    self._refresh_map()

  def _on_delete_all(self) -> None:
    self._confirm(tr("Delete all map data?"), lambda: panel.delete_all(PARAMS, multilang.language))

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
      self._refresh_map(full=self._map_n + 1 >= REGIONS_EVERY)
    super()._render(rect)

  def show_event(self) -> None:
    self._refresh_visibility()
    self._refresh_map()
    self._scroller.show_event()
    self._sync_widgets()   # 不呼叫 ui_state.update_params()：這一頁用不到，而且會去解 CarParams、掃 USB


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


_page: OsmPage | None = None


def open_osm_page() -> None:
  global _page
  if _page is None:   # 只建一次，之後重複使用
    _page = OsmPage()
  gui_app.push_widget(_page)
