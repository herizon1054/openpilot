"""dp - 停車時先定位，以及 OSM/E2E 設定頁顯示的 GPS 狀態。

  run()          在 osm_mapd_launcher 的執行緒裡：每秒看 GPS 訊息，狀態寫到 STATUS_FILE（記憶體，不寫硬碟）
  OffroadGps     manager 用（process_config.py ublox）：沒發動時，開機或熄火後最多 10 分鐘讓 GPS 開著，定位成功就關掉省電
  read()         設定頁（panel.py）用

停車時定位只有 C3 系列（機型回報 tici：C3、C3L、C3XL）、而且「動態 E2E（OSM）」開著時才做；
C3X、C4 的 GPS 和以前一樣只在行車中開。manager 會載入這個檔：保持輕量。
"""
import json
import time
from pathlib import Path

from openpilot.common.hardware import HARDWARE

STATUS_FILE = Path("/dev/shm/dp_gps_status")
OFFROAD_MAX_S = 600.0
KEEP_AFTER_FIX_S = 30.0    # 剛定位時只收到幾顆的星曆，多留一下再關
FAILED_AFTER_S = 180.0
RX_TIMEOUT_S = 5.0         # GPS 重開約 2 秒，不要當成關掉


def offroad_supported() -> bool:
  return HARDWARE.get_device_type() == "tici"


def read() -> dict:
  try:
    d = json.loads(STATUS_FILE.read_text())
    return d if isinstance(d, dict) else {}
  except (OSError, ValueError):
    return {}


class OffroadGps:
  def __init__(self):
    self.since: float | None = None
    self.done = False

  def wanted(self, started: bool, enabled: bool, now: float, fix_start: float) -> bool:
    """fix_start：連續定位開始的時刻（monotonic），沒定位 = 0"""
    if started or not enabled:
      self.since, self.done = None, False
      return False
    if self.since is None:
      self.since = now
    if now - self.since > OFFROAD_MAX_S or (fix_start > 0 and now - max(fix_start, self.since) > KEEP_AFTER_FIX_S):
      self.done = True   # 到下次上路前都不再開
    return not self.done


_offroad = OffroadGps()


def offroad_gps(started: bool, params) -> bool:
  if not offroad_supported():
    return False
  enabled = params.get_bool("dp_lon_osm_e2e")
  return _offroad.wanted(started, enabled, time.monotonic(), float(read().get("fix_start", 0)) if enabled and not started else 0.0)


class GpsStatus:
  """state：searching 定位中 / failed 超過 3 分鐘（仍在找）/ fixed 已定位 / off_fixed 定位後關掉 / off_failed 沒定位就關掉 / idle 還沒開過"""
  def __init__(self, now: float):
    self.search_since = now
    self.fix_start = 0.0
    self.last_rx: float | None = None
    self.was_fixed = False
    self.started = False

  def update(self, now: float, started: bool, rx: bool, fix: bool, used: int, seen: int | None, acc: float) -> dict:
    """rx：這一輪有沒有收到 GPS 訊息；used 定位用了幾顆；seen 有訊號的顆數。None = 這種 GPS 不回報（C4、部分 C3X 的 Quectel）：不顯示顆數"""
    if started != self.started:
      self.started = started
      if started and not self.fix_start:
        self.search_since = now
    if rx:
      if self.last_rx is None or now - self.last_rx > RX_TIMEOUT_S:
        self.search_since = now   # 剛打開
      self.last_rx = now
      if fix and not self.fix_start:
        self.fix_start = now
      elif not fix and self.fix_start:
        self.fix_start, self.search_since = 0.0, now
      self.was_fixed = fix
    on = self.last_rx is not None and now - self.last_rx <= RX_TIMEOUT_S
    if on and self.fix_start:
      return {"state": "fixed", "sats": used if seen is not None else None, "acc": max(round(acc), 1), "fix_start": round(self.fix_start, 1)}
    if on or started:
      if not on:
        self.fix_start, seen = 0.0, None if seen is None else 0
      return {"state": "failed" if now - self.search_since > FAILED_AFTER_S else "searching", "sats": seen}
    self.fix_start = 0.0
    return {"state": "idle" if self.last_rx is None else "off_fixed" if self.was_fixed else "off_failed"}


def run() -> None:
  import openpilot.cereal.messaging as messaging
  from openpilot.common.gps import get_gps_location_service
  from openpilot.common.params import Params
  from openpilot.common.swaglog import cloudlog

  service = get_gps_location_service(Params())
  sm = messaging.SubMaster([service, "ubloxGnss", "deviceState"])
  status, written = GpsStatus(time.monotonic()), None
  seen = 0 if service == "gpsLocationExternal" else None
  while True:
    try:
      rx, end = False, time.monotonic() + 1.0
      while (left := end - time.monotonic()) > 0:
        sm.update(max(int(left * 1000), 1))
        rx = rx or sm.updated[service]
        if sm.updated["ubloxGnss"] and sm["ubloxGnss"].which() == "satReport":
          seen = sum(s.cno > 0 for s in sm["ubloxGnss"].satReport.svs)
        time.sleep(0.2)
      gps = sm[service]
      d = status.update(time.monotonic(), sm["deviceState"].started, rx, gps.hasFix, gps.satelliteCount, seen, gps.horizontalAccuracy)
      if d != written:
        tmp = STATUS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(STATUS_FILE)
        written = d
    except Exception:
      cloudlog.exception("gps_status failed")
      time.sleep(5)
