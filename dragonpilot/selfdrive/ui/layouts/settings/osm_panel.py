"""dp - 裝置設定側邊欄的「OSM」頁（tici / tizi），在 DP 下面。

上半：動態 E2E（OSM）的開關與選項（dragonpilot/settings/min-feat.lon.osm-e2e.py 的 "OSM" 分類，畫法沿用 DP 頁）
下半：圖資的下載、更新、刪除。繁體中文只列台灣，簡體中文只列中國大陸各省。狀態與動作見 osm_mapd/panel.py。
"""
import time
from collections.abc import Callable

from dragonpilot.selfdrive.osm_mapd import panel
from dragonpilot.selfdrive.ui.layouts.settings.dragonpilot import OSM_SECTION, DragonpilotLayout
from dragonpilot.selfdrive.ui.lib.section_header import SectionHeader
from dragonpilot.system.ui.lib.multilang import multilang, tr
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets import DialogResult
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.widgets.list_view import ListItem, button_item

REFRESH_S = 1.0


class OsmLayout(DragonpilotLayout):
  def _shows_section(self, title) -> bool:
    return title == OSM_SECTION

  def _add_extra_items(self) -> None:
    self._refresh_map()
    next(iter(self._toggles.values())).set_subtitle(lambda: self._map.hint or tr("Switch to e2e ahead of traffic lights"))

    check = button_item(lambda: tr("Map Update"), lambda: tr("Check"), lambda: tr("Checked automatically once a day. New versions are only installed while parked."),
                        callback=self._on_check, enabled=lambda: self._map.can_check)
    check.action_item.set_value(lambda: self._map.check_text)
    self._toggles["title_map"] = SectionHeader("OSM Map")
    self._toggles["btn_check"] = check
    for region in self._map.regions:
      self._toggles[f"btn_{region}"] = self._row(region)
    self._toggles["btn_delete_all"] = button_item(lambda: tr("Delete All Map Data"), lambda: tr("Delete"), callback=self._on_delete_all)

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
