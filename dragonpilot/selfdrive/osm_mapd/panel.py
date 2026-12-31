"""「OSM/E2E」設定頁的圖資部分：裝置（osm_panel.py）和 dashy（/api/osm）共用的狀態文字與動作。

這裡只讀寫參數；實際下載 / 更新 / 刪除由 osm_mapd_launcher（osm_data.py）執行。
"""
from typing import NamedTuple

from dragonpilot.selfdrive.gpsd import gps_status
from dragonpilot.selfdrive.osm_mapd.osm_data import CHECK_PARAM, installed_regions
from dragonpilot.selfdrive.osm_mapd.regions import name_of, param_of, visible
from dragonpilot.system.ui.lib.multilang import tr


class RegionRow(NamedTuple):
  region: str
  name: str
  value: str      # 狀態文字
  action: str     # download / cancel / delete
  button: str


class MapState:
  """某一刻的參數快照。"""
  def __init__(self, params, language: str, on: dict[str, bool] | None = None):
    """on：沿用上一次讀到的地區開關（簡體有 31 個，不用每秒都讀檔）"""
    def read(key: str) -> dict:
      v = params.get(key)
      return v if isinstance(v, dict) else {}
    self.regions = visible(language)
    self.enabled = params.get_bool("dp_lon_osm_e2e")
    self.lbm = params.get_bool("dp_lon_lbm")
    self.parked = params.get_bool("IsOffroad")
    self.on = on if on is not None else {r: params.get_bool(param_of(r)) for r in self.regions}
    # 功能關著時下載程式不跑、狀態參數可能是空的：直接看已安裝的檔案
    self.status = read("OsmMapdRegionStatus") if self.enabled else installed_regions()
    s = read("OsmMapdStatus")
    self.gps = gps_status.read()
    self.check = "checking" if params.get_bool(CHECK_PARAM) else str(s.get("check", ""))

  def _installed(self, region: str) -> bool:
    return "version" in self.status.get(region, {})

  def row(self, region: str) -> RegionRow:
    st, on, name = self.status.get(region, {}), self.on.get(region, False), tr(name_of(region))
    if not on:
      return RegionRow(region, name, tr("Deleting") if self._installed(region) else "", "download", tr("Download"))
    if "pct" in st:
      value = f"{tr('Downloading')} {st['pct']}%"
    elif self._installed(region):
      value = f"{st['version']}  {st['size'] / 1e6:.0f} MB"
    elif not self.enabled:
      value = tr("Turn on Dynamic E2E first")
    else:
      value = tr("Waiting for internet") if st.get("waiting") else tr("Waiting")
    if self._installed(region):
      return RegionRow(region, name, value, "delete", tr("Delete"))
    return RegionRow(region, name, value, "cancel", tr("Cancel"))

  def rows(self) -> list[RegionRow]:
    return [self.row(r) for r in self.regions]

  @property
  def can_check(self) -> bool:
    return self.enabled and self.parked and self.check != "checking" and any(self.on[r] and self._installed(r) for r in self.regions)

  @property
  def check_text(self) -> str:
    if not self.enabled:
      return tr("Turn on Dynamic E2E first")
    if not self.parked:
      return tr("Only when parked")
    return {"checking": tr("Checking"), "latest": tr("Up to date"), "updated": tr("Updated"), "failed": tr("Update failed")}.get(self.check, "")

  @property
  def gps_text(self) -> str:
    if not self.enabled:
      return tr("Turn on Dynamic E2E first")
    counted = self.gps.get("sats") is not None
    text = {"searching": tr("Locating, {} satellites found") if counted else tr("Locating"),
            "failed": tr("Not located, still trying, {} satellites found") if counted else tr("Not located, still trying"),
            "fixed": tr("Located, {} satellites, within {} m") if counted else tr("Located, within {1} m"), "off_fixed": tr("Located, GPS off until driving"),
            "off_failed": tr("Not located, tries again when driving")}.get(self.gps.get("state", ""), tr("Starts when driving"))
    return text.format(self.gps.get("sats"), self.gps.get("acc", 0))

  @property
  def gps_description(self) -> str:
    if not gps_status.offroad_supported():
      return ""
    return tr("Also locates for up to 10 minutes after starting up or parking, and turns the GPS off once located.")

  @property
  def hint(self) -> str:
    return "" if self.lbm else tr("Turn on LBM first")


def set_region(params, region: str, on: bool) -> None:
  params.put_bool(param_of(region), on, block=True)


def delete_all(params, language: str) -> None:
  for r in visible(language):
    params.put_bool(param_of(r), False, block=True)


def request_check(params) -> None:
  params.put_bool(CHECK_PARAM, True, block=True)
