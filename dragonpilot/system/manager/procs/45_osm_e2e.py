from opendbc.car.structs import car
from dragonpilot.selfdrive.osm_mapd.osm_data import pending_delete
from openpilot.common.params import Params
from openpilot.system.manager.process import PythonProcess
from openpilot.system.manager.process_config import and_, only_onroad


# dp - 動態 E2E（OSM）。沒開開關就完全不跑，不佔 CPU 也不下載地圖。
def osm_e2e(started: bool, params: Params, CP: car.CarParams) -> bool:
  return params.get_bool("dp_lon_osm_e2e")


# 主開關關著也要能刪圖資：有地區關掉、檔案還在時才跑，刪完就停
def osm_mapd(started: bool, params: Params, CP: car.CarParams) -> bool:
  return params.get_bool("dp_lon_osm_e2e") or pending_delete(params)


PROCS = [
  # GPS + 慣導 + 輪速 -> gpsLocationIns
  PythonProcess("gps_ins_fuser", "dragonpilot.selfdrive.gpsd.gps_ins_fuser", and_(osm_e2e, only_onroad)),
  # 停車時也要跑：下載 / 更新地圖
  PythonProcess("osm_mapd", "dragonpilot.selfdrive.osm_mapd.osm_mapd_launcher", osm_mapd),
]
