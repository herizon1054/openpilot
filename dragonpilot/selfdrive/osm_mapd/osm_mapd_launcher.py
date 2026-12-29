#!/usr/bin/env python3
"""CandyPilot osm_mapd 啟動與 cereal (gpsLocationIns -> liveMapDataSP) 橋接器。

dp1.0_crazy 版（原版：Candy0707/osm_mapd 8462164），和原版的差異：
1. 執行檔直接放在 prebuilt/（由這個資料夾的 Go 原始碼編譯），不從 GitHub 下載、不會自動換版。
   啟動時複製到資料目錄再執行，所以用 Windows 覆蓋 / 上傳掉了執行權限也沒關係。
2. 多發佈 liveMapDataSP.e2eAhead（動態 E2E 用）。
3. Go 程式或橋接出錯時等 5 秒重來（manager 不會重啟結束的程式）；launcher 被強制結束時 Go 程式跟著結束。
4. 圖資下載 / 更新 / 刪除改由 osm_data.py 在背景執行緒做（原版由 Go 程式在比對的同一個執行緒下載，會卡住比對），
   Go 程式加 --no-update，只負責偵測檔案變動後重新載入。
5. 圖資狀態寫到 OsmMapdRegionStatus / OsmMapdStatus，裝置和 dashy 的 OSM/E2E 頁讀這兩個（panel.py）。
6. 沒有新的 GPS 時不重複發佈舊資料。

Author: Candy
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from dragonpilot.selfdrive.osm_mapd.osm_data import DATA_DIR, RegionData
from dragonpilot.selfdrive.osm_mapd.regions import ALL, param_of

SOCKET_PATH = "/dev/shm/osm_mapd_cereal.sock"
MODULE_ROOT = Path(__file__).resolve().parent
STATUS_EVERY_S = 1.0
RETRY_S = 5.0


def prepare_binary() -> Path:
  """把 prebuilt/ 的執行檔放到資料目錄（內容相同就不重寫）並給執行權限。"""
  arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "amd64"
  src = MODULE_ROOT / "prebuilt" / f"osm_mapd-linux-{arch}"
  if not src.exists():
    raise FileNotFoundError(f"{src} 不存在，請執行 prebuilt/build.sh {arch}")
  data = src.read_bytes()
  dst = DATA_DIR / "bin" / src.name
  dst.parent.mkdir(parents=True, exist_ok=True)
  if not dst.exists() or dst.read_bytes() != data:
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(dst)
  dst.chmod(0o755)
  return dst


def die_with_parent() -> None:
  """launcher 被 SIGKILL 時，Go 程式也要結束（PR_SET_PDEATHSIG）。"""
  ctypes.CDLL(None).prctl(1, signal.SIGKILL)


def current_language(params: Params) -> str:
  return str(params.get("LanguageSetting") or "en").removeprefix("main_")


class StatusWriter:
  """設定頁顯示用；內容有變才寫參數。自己一個執行緒：地圖引擎還在解壓、出錯重啟時，下載進度照樣要更新。"""
  def __init__(self, params: Params, data: RegionData):
    self.params = params
    self.data = data
    self.no_gps = False
    self._written: dict[str, dict] = {}

  def update(self, onroad: bool, has_fix: bool) -> None:
    self.data.onroad = onroad
    self.no_gps = onroad and not has_fix

  def write(self) -> None:
    for key, value in (("OsmMapdRegionStatus", self.data.status()),
                       ("OsmMapdStatus", {"check": self.data.check, "no_gps": self.no_gps})):
      if value != self._written.get(key):
        self.params.put(key, value)
        self._written[key] = value

  def run(self) -> None:
    while True:
      try:
        self.write()
      except Exception:
        cloudlog.exception("osm_mapd: status failed")
      time.sleep(STATUS_EVERY_S)


def connect_socket(path: str, timeout_sec: float = 15.0) -> socket.socket:
  """等待 Go 守護程式建立 Unix Socket 並連線。"""
  deadline = time.monotonic() + timeout_sec
  while time.monotonic() < deadline:
    if os.path.exists(path):
      try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(path)
        return sock
      except OSError:
        pass
    time.sleep(0.1)
  raise TimeoutError(f"連線至 osm_mapd socket 逾時: {path}")


def assign_if_exists(msg: Any, field: str, value: Any) -> None:
  """安全寫入 Cap'n Proto 欄位：若分支尚未補齊擴充欄位，自動略過不崩潰。"""
  if hasattr(msg, field):
    setattr(msg, field, value)


def publish_live_map_data_sp(pm: Any, payload: dict[str, Any], valid: bool, fused: bool = False) -> None:
  """將 Go 引擎回傳的 JSON 結果寫入原生 Cap'n Proto `liveMapDataSP` 並發佈。"""
  msg = messaging.new_message("liveMapDataSP")
  msg.valid = valid
  liveMap = msg.liveMapDataSP

  # --- 既有欄位 (@0 ~ @6) ---
  assign_if_exists(liveMap, "speedLimitValid", bool(payload.get("speed_limit_valid", False)))
  assign_if_exists(liveMap, "speedLimit", float(payload.get("speed_limit", 0.0)))
  assign_if_exists(liveMap, "speedLimitAheadValid", bool(payload.get("speed_limit_ahead_valid", False)))
  assign_if_exists(liveMap, "speedLimitAhead", float(payload.get("speed_limit_ahead", 0.0)))
  assign_if_exists(liveMap, "speedLimitAheadDistance", float(payload.get("speed_limit_ahead_distance", 0.0)))

  assign_if_exists(liveMap, "roadName", str(payload.get("roadName", payload.get("road_name", ""))))
  assign_if_exists(liveMap, "ref", str(payload.get("ref", "")))

  # --- 紅綠燈 ---
  tl_target = liveMap.trafficLightAhead
  assign_if_exists(tl_target, "valid", bool(payload.get("traffic_light_ahead_valid", False)))
  assign_if_exists(tl_target, "distance", float(payload.get("traffic_light_ahead_distance", 0.0)))

  # --- 停止牌 ---
  ss_target = liveMap.stopSignAhead
  assign_if_exists(ss_target, "valid", bool(payload.get("stop_sign_ahead_valid", False)))
  assign_if_exists(ss_target, "distance", float(payload.get("stop_sign_ahead_distance", 0.0)))

  # --- 測速照相 ---
  sc_target = liveMap.speedCameraAhead
  assign_if_exists(sc_target, "valid", bool(payload.get("speed_camera_ahead_valid", False)))
  assign_if_exists(sc_target, "distance", float(payload.get("speed_camera_ahead_distance", 0.0)))
  assign_if_exists(sc_target, "speedLimit", float(payload.get("speed_camera_ahead_speed_limit", 0.0)))
  assign_if_exists(sc_target, "type", str(payload.get("speed_camera_ahead_type", "")))

  # --- 即時路況事件 ---
  ti_target = liveMap.trafficIncidentAhead
  assign_if_exists(ti_target, "valid", bool(payload.get("traffic_incident_ahead_valid", False)))
  assign_if_exists(ti_target, "distance", float(payload.get("traffic_incident_ahead_distance", 0.0)))
  assign_if_exists(ti_target, "type", str(payload.get("traffic_incident_ahead_type", "")))
  assign_if_exists(ti_target, "description", str(payload.get("traffic_incident_ahead_description", "")))

  # --- 前方道路幾何與曲率陣列（roadPath: 0..200m 每 10m 一格共 21 格，車體座標系） ---
  rp = payload.get("road_path")
  if isinstance(rp, dict) and hasattr(liveMap, "roadPath"):
    rp_target = liveMap.roadPath
    assign_if_exists(rp_target, "valid", bool(rp.get("valid", False)))
    if rp.get("x"):
      rp_target.x = [float(v) for v in rp["x"]]
    if rp.get("y"):
      rp_target.y = [float(v) for v in rp["y"]]
    if rp.get("c"):
      rp_target.c = [float(v) for v in rp["c"]]
    if rp.get("t"):
      rp_target.t = [float(v) for v in rp["t"]]

  # --- 獨立 CMS 路況看板 ---
  cms_target = liveMap.cmsAhead
  assign_if_exists(cms_target, "valid", bool(payload.get("cms_valid", False)))
  assign_if_exists(cms_target, "distance", float(payload.get("cms_distance", 0.0)))
  assign_if_exists(cms_target, "type", str(payload.get("cms_type", "")))
  assign_if_exists(cms_target, "text", str(payload.get("cms_text", "")))

  # --- 獨立 VD 車流偵測 ---
  vd_target = liveMap.vdAhead
  assign_if_exists(vd_target, "valid", bool(payload.get("vd_valid", False)))
  assign_if_exists(vd_target, "distance", float(payload.get("vd_distance", 0.0)))
  assign_if_exists(vd_target, "speedMps", float(payload.get("vd_speed_mps", 0.0)))
  assign_if_exists(vd_target, "occupancy", float(payload.get("vd_occupancy", 0.0)))
  assign_if_exists(vd_target, "roadClosed", bool(payload.get("vd_road_closed", False)))

  # --- dp1.0_crazy：動態 E2E（OSM）目標 ---
  e2e = payload.get("e2e") or {}
  dst = liveMap.e2eAhead
  dst.matched = bool(e2e.get("matched", False))
  dst.ambiguous = bool(payload.get("map_match_ambiguous", False))
  dst.adjacentRoads = min(int(payload.get("adjacent_roads", 0)), 255)
  dst.highway = str(e2e.get("highway", ""))
  dst.horizontalStd = float(payload.get("last_gps_accuracy", 0.0))
  dst.fused = fused
  dst.targets = [{"id": int(t["id"]), "distance": float(t["d"]), "kind": str(t["kind"])} for t in e2e.get("targets") or []]
  dst.curves = [{"distance": float(c["d"]), "curvature": float(c["k"])} for c in e2e.get("curves") or []]
  cam = e2e.get("camera")
  if cam:
    dst.camera = {"id": str(cam["id"]), "distance": float(cam["d"]), "limitKph": float(cam["limit"]),
                  "sectionM": float(cam["section_m"]), "fast": bool(cam["fast"])}

  pm.send("liveMapDataSP", msg)


def run_once(params: Params, status: StatusWriter) -> None:
  """啟動 Go 程式並橋接，直到 Go 程式結束或連線中斷。"""
  gps_service = params.get("OsmMapdGpsService", return_default=True)
  proc = subprocess.Popen(
    [
      str(prepare_binary()),
      "--data-dir", str(DATA_DIR),
      "--params-dir", params.get_param_path(),
      "--socket", SOCKET_PATH,
      "--regions-config", str(MODULE_ROOT / "config" / "regions.json"),
      "--no-update",
    ],
    preexec_fn=die_with_parent,
  )
  sock = None
  try:
    # 在 SD845 8核 上優先限定在小核 (0~3)，避免搶控制迴圈的大核 (4~7)
    try:
      os.sched_setaffinity(proc.pid, set(range(min(4, os.cpu_count() or 1))))
    except (AttributeError, OSError):
      pass

    sm = messaging.SubMaster([gps_service], poll=gps_service)
    pm = messaging.PubMaster(["liveMapDataSP"])
    # 第一次開機要先解壓縮地圖才會開 socket，給久一點
    sock = connect_socket(SOCKET_PATH, timeout_sec=120.0)
    sock_file = sock.makefile("r", encoding="utf-8")
    was_valid = False

    while proc.poll() is None:
      sm.update()
      onroad = sm.alive[gps_service]
      if sm.updated[gps_service] and sm[gps_service].hasFix:
        gps = sm[gps_service]
        sock.sendall((json.dumps(gps_request(gps)) + "\n").encode("utf-8"))
        line = sock_file.readline()
        if not line:
          break
        was_valid = bool(sm.valid[gps_service])
        publish_live_map_data_sp(pm, json.loads(line), valid=was_valid, fused=bool(gps.fused))
      elif was_valid and (sm.updated[gps_service] or not onroad):
        was_valid = False
        publish_live_map_data_sp(pm, {}, valid=False)
      status.update(onroad, bool(sm[gps_service].hasFix))
  finally:
    if sock is not None:
      sock.close()
    if proc.poll() is None:
      proc.terminate()
      try:
        proc.wait(timeout=5)
      except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def gps_request(gps: Any) -> dict[str, Any]:
  """gpsLocationIns -> Go 端 GPSLocationIns（JSON）。NaN / inf 不是合法 JSON，換成 0。"""
  def f(v: float) -> float:
    return float(v) if math.isfinite(v) else 0.0
  return {
    "has_fix": bool(gps.hasFix),
    "gps_ok": bool(gps.gpsOK),
    "fused": bool(gps.fused),
    "latitude": f(gps.latitude),
    "longitude": f(gps.longitude),
    "altitude": f(gps.altitude),
    "speed": f(gps.speed),
    "bearing_deg": f(gps.bearingDeg),
    "pitch_deg": f(gps.pitchDeg),
    "horizontal_accuracy": f(gps.horizontalAccuracy),
    "vertical_accuracy": f(gps.verticalAccuracy),
    "bearing_accuracy_deg": f(gps.bearingAccuracyDeg),
    "delta_alt_15s": f(gps.deltaAlt15s),
    "road_grade_pct": f(gps.roadGradePct),
    "gps_dropout_sec": f(gps.gpsDropoutSec),
    "gps_latency_sec": f(gps.gpsLatencySec),
    "wheel_speed_scale": f(gps.wheelSpeedScale),
    "wheel_speed_offset": f(gps.wheelSpeedOffset),
    "position_error": f(gps.positionError),
  }


def main() -> None:
  def _shutdown(_signum: int, _frame: Any) -> None:
    sys.exit(0)  # run_once 的 finally 會關掉 Go 程式

  signal.signal(signal.SIGINT, _shutdown)
  signal.signal(signal.SIGTERM, _shutdown)

  params = Params()
  data = RegionData(params, DATA_DIR, lambda: current_language(params))
  status = StatusWriter(params, data)
  # 主開關關著時，manager 只在有圖資等著刪除時啟動這個程式（procs/45_osm_e2e.py）：只刪除，不下載、不跑 Go
  while not params.get_bool("dp_lon_osm_e2e"):
    data.delete_unwanted([r for r in ALL if params.get_bool(param_of(r))])
    status.write()
    time.sleep(1.0)
  threading.Thread(target=status.run, name="osm_status", daemon=True).start()
  data.start()   # 和 Go 程式無關，Go 出錯時照樣能下載 / 刪除
  while True:
    try:
      run_once(params, status)
      cloudlog.error("osm_mapd: engine exited, restarting")
    except Exception:
      cloudlog.exception("osm_mapd: restarting")
    time.sleep(RETRY_S)


if __name__ == "__main__":
  main()
