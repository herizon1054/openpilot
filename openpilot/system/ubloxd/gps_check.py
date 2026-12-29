#!/usr/bin/env python3
"""GPS / 校時 / 星曆檢查工具。

  在家測（SSH，車子沒發動、室內也可以）：
    cd /data/openpilot && python3 openpilot/system/ubloxd/gps_check.py --home
      GPS 沒開的話，暫時打開來測，測完或按 Ctrl+C 就關掉；車子一發動就立刻讓給行車程式。
      室內收不到衛星很正常，所以看的是「晶片有沒有收下星曆」，不看有沒有定位。
  在車上測（GPS 已經開著）：不加 --home，只看、不動 GPS。
      --seconds 300    最多等 GPS 多久（預設 180 秒，成功後會提早結束）
      --no-download    不下載 BKG / NOAA 的檔案（省流量）
      --gps-only       只看 GPS
  看錄下來的 log（rlog.zst / qlog.zst，可以一次給好幾個）：
    python3 openpilot/system/ubloxd/gps_check.py --log rlog.zst

不改系統時間、不改設定。結果同時存到 /data/gps_check.txt（加 --out 可以改）。報告不含座標。
"""
import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

for root in (Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else Path("/"), Path("/data/openpilot")):
  if (root / "openpilot/cereal").is_dir():
    sys.path[:0] = [str(p) for p in (root, *(root / d for d in ("msgq_repo", "opendbc_repo", "rednose_repo", "tinygrad_repo"))) if p.is_dir()]
    break

TW = timezone(timedelta(hours=8))
GNSS = {0: "GPS", 1: "SBAS", 2: "Galileo", 3: "北斗", 5: "QZSS", 6: "GLONASS"}
SVS_USED, SVS_HAS_EPH = 1 << 3, 1 << 11      # UBX-NAV-SAT flags
TIME_OK_S = 2.
EPH_IN_CHIP = 4                              # 這麼多顆有星曆就能很快定位
GPS_PROCS = ("openpilot.system.ubloxd.pigeond", "openpilot.system.ubloxd.ubloxd")
LOG_WORDS = ("AGPS", "AssistNow", "igeon", "ublox", "time confirmed", "Setting time", "setting time", "system time", "time source")

lines: list[str] = []
problems: list[str] = []
where = ""     # 看多個 log 時，標出是哪一個


def say(text: str = "") -> None:
  print(text, flush=True)
  lines.append(text)


def check(ok: bool | None, text: str, problem: str | None = None) -> None:
  say(f"  {'✓' if ok else '－' if ok is None else '✗'} {text}")
  if ok is False:
    problems.append(where + (problem or text))


def section(title: str) -> None:
  say(f"\n【{title}】")


def tw(t: datetime) -> str:
  return t.astimezone(TW).strftime("%m-%d %H:%M:%S")


# ---------------- 裝置 ----------------
def check_device() -> bool:
  """回傳：是不是 u-blox"""
  from openpilot.common.hardware import HARDWARE
  from openpilot.common.params import Params
  from openpilot.system.manager.process_config import ublox_available
  section("裝置")
  params, ublox = Params(), ublox_available()
  say(f"  機型 {HARDWARE.get_device_type()}，GPS 晶片 {'u-blox' if ublox else 'Quectel（不使用星曆，也不會停車先定位）'}")
  say(f"  分支 {params.get('GitBranch')}  版本 {str(params.get('GitCommit'))[:7]}  開機 {time.clock_gettime(time.CLOCK_BOOTTIME) / 60:.1f} 分鐘")
  say(f"  車輛 {'未發動' if params.get_bool('IsOffroad') else '已發動'}，動態 E2E（OSM）{'開' if params.get_bool('dp_lon_osm_e2e') else '關'}")
  return ublox


# ---------------- 校時 ----------------
def check_time() -> None:
  from openpilot.common.params import Params
  from openpilot.common.time_helpers import NTP_SYNCED_FILE, system_time_valid, time_source
  from openpilot.system import timed
  from openpilot.system.ubloxd import phone_assist
  section("校時")
  source = time_source()
  names = {"gps": "GPS", "net": "網站時間", "phone": "手機（opview）", "ntp": "NTP"}
  say(f"  系統時間 {tw(datetime.now(UTC))}（台灣）")
  check(bool(source) and system_time_valid(), f"時間已確認，來源：{names[source]}" if source in names else "時間還沒確認（沒有網路、手機，也還沒定位）")
  check(None, f"NTP {'已同步' if NTP_SYNCED_FILE.exists() else '沒有同步'}；開機時鐘記錄為{'不準' if Params().get_bool('ClockUnreliable') else '正常'}")

  if not hasattr(timed, "server_time"):
    check(False, "這個版本的網站校時有錯（可能慢一天），請更新")
  else:
    for host in timed.TIME_HOSTS:
      try:
        t, at = timed.server_time(host)
      except Exception as e:
        check(None, f"{host}：不能用（{type(e).__name__}）")
        continue
      # Date 只到秒：實際時間平均多半秒
      offset = time.time() - (time.monotonic() - at) - t.replace(tzinfo=UTC).timestamp() - 0.5
      check(True if abs(offset) <= TIME_OK_S else None, f"{host}：系統時間差 {offset:+.1f} 秒")
    t = timed.get_net_time()
    if t is None:
      check(False, "網站校時不能用：沒有兩個網站的時間一致（沒有網路？）")
    else:
      offset = time.time() - t.replace(tzinfo=UTC).timestamp()
      check(abs(offset) <= TIME_OK_S + 1, f"網站校時（兩個網站一致才採用）：系統時間差 {offset:+.1f} 秒")
  phone = phone_assist.phone_time()
  if phone is None:
    check(None, "手機時間：沒有收到（comma 自己先校好時間就不會收）")
  else:
    check(None, f"手機時間：差 {time.time() - phone.replace(tzinfo=UTC).timestamp():+.1f} 秒")


# ---------------- 星曆 ----------------
def eph_info(dat: bytes) -> tuple[int, int, float]:
  """（檔案裡的 GPS 衛星數, 現在有效的, 有效時間中位數（分鐘））"""
  import struct
  from openpilot.system.ubloxd import agps
  msgs = [m for m in agps.split_messages(dat) if m.startswith(agps.MGA_GPS_EPH) and m[6] == 1]
  now = datetime.now(UTC)
  sow = ((now - agps.GPS_EPOCH).total_seconds() + 18) % agps.WEEK_S
  good = [m for m in agps.usable(msgs, now) if m.startswith(agps.MGA_GPS_EPH)]
  left = sorted(((struct.unpack_from("<H", m, 46)[0] * 16 - sow + agps.WEEK_S / 2) % agps.WEEK_S - agps.WEEK_S / 2 + agps.EPH_VALID_S) / 60 for m in good)
  return len({m[8] for m in msgs}), len({m[8] for m in good}), left[len(left) // 2] if left else 0.


def describe(dat: bytes) -> tuple[bool, str]:
  total, good, left = eph_info(dat)
  return good >= 8, f"{total} 顆衛星，現在有效 {good} 顆" + (f"，還能用約 {left:.0f} 分鐘" if good else "（過期或沒有內容）")


def check_ephemeris(download: bool) -> None:
  from openpilot.common.params import Params
  from openpilot.system.ubloxd import agps, phone_assist
  section("星曆")
  usable = []   # 現在至少有一個來源能用

  def local(name: str, path: Path) -> None:
    if not path.exists():
      check(None, f"{name}：沒有")
      return
    ok, text = describe(path.read_bytes())
    usable.append(ok)
    check(ok or None, f"{name}：{text}")
  local("手機（opview）送來的", phone_assist.AGPS_FILE)
  if hasattr(agps, "BROADCAST_FILE"):
    local("comma 上次自己抓的", agps.BROADCAST_FILE)

  dongle = Params().get("DongleId")
  check(None, f"comma 官方：{'沒註冊，不會使用' if dongle in (None, 'UnregisteredDevice') else '已註冊，會優先使用（這裡不測）'}")

  t = time.monotonic()
  try:
    ok, text = describe(agps.from_public())
    usable.append(ok)
    check(ok or None, f"GitHub：{text}，下載 {time.monotonic() - t:.1f} 秒" + ("" if ok else "。GitHub 排程延遲，會改抓下面的來源"))
  except Exception as e:
    check(None, f"GitHub：失敗（{type(e).__name__}: {str(e)[:80]}）")

  if not download:
    check(None, "BKG / NOAA：略過（--no-download）")
  else:
    try:
      from openpilot.system.ubloxd import broadcast_eph as B
    except ImportError:
      check(None, "BKG / NOAA：這個版本還不支援，請更新")
    else:
      direct = []
      now = datetime.now(UTC)
      urls = B.urls(now)
      # UTC 換日後今天的檔案還很小，改看前一天的
      day = (now if now.hour >= 3 else now - timedelta(days=1)).strftime("/%j/")
      for url in (u for u in urls if day in u):
        name = f"BKG 檔案 {url.split('BRDC00WRD_')[1][0]}" if "bkg" in url else "NOAA"
        t = time.monotonic()
        try:
          text = B.read(url, time.monotonic() + 60)
          t1 = time.monotonic()
          best = B.pick(B.parse_rinex(text), B.gps_seconds(datetime.now(UTC)) + B.LEAP_S)
          ok, info = describe(b"".join(map(B.mga_gps_eph, best.values())))
          direct.append(ok)
          check(ok or None, f"{name}：{info}，下載 {t1 - t:.1f} 秒、轉檔 {time.monotonic() - t1:.1f} 秒（{len(text) / 1e6:.1f} MB）")
        except Exception as e:
          direct.append(False)
          check(None, f"{name}：失敗（{type(e).__name__}: {str(e)[:80]}）")
      check(any(direct), "comma 可以自己抓星曆" if any(direct) else "BKG 和 NOAA 都抓不到能用的星曆")
      usable += direct
  check(any(usable), "目前至少有一個星曆來源能用" if any(usable) else "目前沒有任何能用的星曆：第一次定位會很慢")

  try:
    conn = http.client.HTTPConnection("127.0.0.1", 5088, timeout=3)
    conn.request("GET", "/api/opview/assist")
    r = conn.getresponse()
    body = r.read()
    conn.close()
    if r.status == 200:
      d = json.loads(body)
      check(True, f"opview 協助端點正常：{'需要' if d['need_time'] else '不需要'}手機校時，{'需要' if d['need_agps'] else '不需要'}手機的星曆")
    else:
      check(None, {409: "opview 協助端點：comma 端 opview 開關沒開，手機幫不上忙", 404: "opview 協助端點：這個版本沒有"}.get(r.status, f"opview 協助端點：HTTP {r.status}"))
  except Exception as e:
    check(None, f"opview 協助端點：連不到 DASHY（{type(e).__name__}）")


# ---------------- 程式自己的紀錄 ----------------
def interesting(raw: str) -> str | None:
  try:
    j = json.loads(raw)
    # 存在檔案裡的欄位名稱帶型別（msg$s），即時訊息的沒有
    msg = next(v for k, v in j.items() if k.split("$")[0] == "msg")
    msg = msg if isinstance(msg, str) else json.dumps(msg, ensure_ascii=False)
  except (ValueError, AttributeError, StopIteration):
    return None
  if "\x1b[" in msg or not any(w in msg for w in LOG_WORDS):   # \x1b：manager 每秒的程序清單
    return None
  exc = str(j.get("exc_info") or "").strip().splitlines()
  return f"{tw(datetime.fromtimestamp(j.get('created', 0), UTC))} {msg[:200]}" + (f" ← {exc[-1][:120]}" if exc else "")


def show_history() -> None:
  from openpilot.common.hardware.hw import Paths
  section("程式紀錄（最近的 GPS / 校時相關訊息）")
  found: list[str] = []
  for f in sorted(Path(Paths.swaglog_root()).glob("swaglog.*"))[-90:]:
    try:
      found += [m for raw in f.read_text(errors="replace").splitlines() if any(w in raw for w in LOG_WORDS) and (m := interesting(raw))]
    except OSError:
      pass
  for m in found[-30:]:
    say(f"    {m}")
  if not found:
    say("    沒有")


# ---------------- GPS ----------------
class Monitor:
  """即時訊息和 log 都用這個"""
  def __init__(self, live: bool, home: bool = False):
    self.live, self.home = live, home
    self.start = self.first_msg = self.first_fix = self.last = None
    self.fix = False
    self.sats: dict[str, tuple[int, int, int, float]] = {}   # 系統 → 有訊號、用於定位、有星曆、最強訊號
    self.most: Counter = Counter()
    self.used = self.strongest = 0
    self.with_eph = 0       # 晶片手上有星曆的 GPS 衛星，包括現在收不到訊號的
    self.reported = False
    self.eph = 0
    self.acc = 0.
    self.lost = 0
    self.time_error: float | None = None
    self.time_errors: list[float] = []
    self.last_print = -1e9
    self.raw = 0

  def feed(self, t: float, which: str, msg, wall: float | None = None) -> None:
    if self.start is None:
      self.start = t
    self.last = t
    if which == "ubloxRaw":
      self.raw += 1
    elif which == "ubloxGnss" and msg.which() == "satReport":
      now: dict[str, list] = {}
      self.reported = True
      eph = 0
      for s in msg.satReport.svs:
        if s.gnssId == 0:
          eph += bool(s.flagsBitfield & SVS_HAS_EPH)
        if s.cno > 0:
          x = now.setdefault(GNSS.get(s.gnssId, str(s.gnssId)), [0, 0, 0, 0])
          x[0] += 1
          x[1] += bool(s.flagsBitfield & SVS_USED)
          x[2] += bool(s.flagsBitfield & SVS_HAS_EPH)
          x[3] = max(x[3], s.cno)
      self.sats = {k: tuple(v) for k, v in now.items()}
      for k, v in now.items():
        self.most[k] = max(self.most[k], v[0])
        self.strongest = max(self.strongest, v[3])
      self.eph = eph
      self.with_eph = max(self.with_eph, eph)
    elif which in ("gpsLocationExternal", "gpsLocation"):
      if self.first_msg is None:
        self.first_msg = t
      if msg.hasFix and self.first_fix is None:
        self.first_fix = t
      self.lost += self.fix and not msg.hasFix
      self.fix, self.used, self.acc = msg.hasFix, msg.satelliteCount, msg.horizontalAccuracy
      if msg.hasFix and wall is not None:
        self.time_error = wall - msg.unixTimestampMillis / 1000
        self.time_errors.append(self.time_error)
    if t - self.last_print >= (5 if self.live else 15) and which in ("gpsLocationExternal", "gpsLocation"):
      self.last_print = t
      say(f"  {t - self.start:6.0f} 秒  {self.text()}")

  def text(self) -> str:
    sats = "、".join(f"{k} {v[0]} 顆（有星曆 {v[2]}，最強 {v[3]}）" for k, v in sorted(self.sats.items())) or ("沒有衛星訊號" if self.reported else "還沒有衛星清單")
    if self.reported:
      sats += f"｜晶片有 {self.eph} 顆 GPS 星曆"
    return (f"已定位 {self.used} 顆，誤差約 {self.acc:.1f} 公尺" if self.fix else "未定位") + f"｜{sats}"

  def summary(self) -> None:
    if self.first_msg is None:
      check(False, "沒有收到 GPS 訊息：GPS 程式沒在跑，或晶片沒有回應" if not self.raw else "GPS 晶片有資料，但沒有位置訊息")
      return
    check(True if self.first_fix is not None else None if self.home else False, f"定位成功：開始看之後 {self.first_fix - self.start:.0f} 秒" if self.first_fix is not None else f"{self.last - self.start:.0f} 秒內沒有定位" + ("（室內很正常，移到窗邊或戶外再看定位時間）" if self.home else ""))
    if self.live and self.first_fix is not None:
      early = self.first_fix - self.start < 2
      check(None, "開始看的時候已經定位了，看不出花了多久" if early else f"定位時間點：開機後 {self.first_fix:.0f} 秒")
    if self.lost:
      check(None, f"定位後中斷 {self.lost} 次")
    if self.reported:
      check(None, "最多同時收到：" + ("、".join(f"{k} {n} 顆" for k, n in self.most.most_common()) or "0 顆"))
      ok = self.with_eph >= EPH_IN_CHIP
      check(ok, f"晶片手上有 {self.with_eph} 顆 GPS 衛星的星曆" + ("：星曆有送進去" if ok else "：太少，星曆沒有送進去，或時間、位置不對"))
      if not self.most["GPS"] and not self.home:
        check(False, "完全沒收到 GPS 衛星的訊號：通常是沒有星曆、時間不對，或在室內")
      if self.strongest and not self.home:
        check(self.strongest >= 30 or None, f"最強訊號 {self.strongest} dBHz" + ("" if self.strongest >= 30 else "：偏弱，請移到戶外空曠處"))
    if self.time_errors:
      e = sorted(self.time_errors)[len(self.time_errors) // 2]
      check(abs(e) <= TIME_OK_S, f"系統時間和 GPS 時間差 {e:+.2f} 秒")


def running(names=GPS_PROCS, exclude=()) -> bool:
  for p in Path("/proc").iterdir():
    if p.name.isdigit() and int(p.name) not in exclude:
      try:
        args = (p / "cmdline").read_bytes().split(b"\0")
      except OSError:
        continue
      if any(n.encode() in args for n in names):
        return True
  return False


class OwnGps:
  """在家測：GPS 沒開時自己開。只在車輛沒發動、manager 也沒開的時候；情況一變就關掉"""
  def __init__(self, parked):
    self.parked = parked
    self.procs: list[subprocess.Popen] = []
    self.next_scan = 0.

  def update(self) -> None:
    now = time.monotonic()
    scan = now >= self.next_scan
    if scan:
      self.next_scan = now + 1
    if self.procs and (not self.parked() or (scan and running(exclude=[p.pid for p in self.procs]))):
      # 直接結束：行車程式的 pigeond 啟動時會自己重開電源，這裡再關電源會把它的 GPS 關掉
      self.stop(signal.SIGKILL)
      say("    行車程式要用 GPS，已讓出")
    elif not self.procs and scan and self.parked() and not running():
      say("    GPS 沒有開，暫時打開來測")
      # 自己的 process group：Ctrl+C 由這裡依序關，不會關到一半
      self.procs = [subprocess.Popen([sys.executable, "-m", n], cwd=sys.path[0], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True) for n in GPS_PROCS]

  def crashed(self) -> bool:
    return any(p.poll() is not None for p in self.procs)

  def stop(self, sig=signal.SIGINT) -> None:
    for p in self.procs:
      if p.poll() is None:
        p.send_signal(sig)     # SIGINT： pigeond 收到後會關掉 GPS 電源
    for p in self.procs:
      try:
        p.wait(10)
      except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    self.procs = []


def stop_on_signal(*_) -> None:
  raise KeyboardInterrupt


def watch_gps(seconds: float, home: bool) -> None:
  import openpilot.cereal.messaging as messaging
  from openpilot.common.gps import get_gps_location_service
  from openpilot.common.params import Params
  section("GPS 即時狀態（按 Ctrl+C 可提前結束）")
  params = Params()
  service = get_gps_location_service(params)
  own = None
  if home:
    if service == "gpsLocationExternal":
      own = OwnGps(lambda: params.get_bool("IsOffroad"))
      # SSH 斷線或被結束時也要把 GPS 關掉
      signal.signal(signal.SIGTERM, stop_on_signal)
      signal.signal(signal.SIGHUP, stop_on_signal)
    else:
      say("  這台不是 u-blox，GPS 只在車輛發動時開，在家只能測校時")
      return
  names = [service, "ubloxGnss", "ubloxRaw"]
  sm = messaging.SubMaster(names)
  m = Monitor(live=True, home=home)
  begin = m.start = time.monotonic()
  hinted, good_since = False, None
  try:
    while (now := time.monotonic()) - begin < seconds:
      if own is not None:
        if own.crashed():
          check(False, "GPS 程式啟動後自己結束了，原因看下面的程式紀錄")
          break
        own.update()
      sm.update(200)
      for n in names:
        if sm.updated[n]:
          m.feed(sm.logMonoTime[n] / 1e9, n, sm[n], time.time() - (time.monotonic() - sm.logMonoTime[n] / 1e9))
      if not home and not hinted and m.first_msg is None and now - begin > 10:
        hinted = True
        say("    還沒有 GPS 訊息：GPS 只在車輛發動時開。在家測請加 --home")
      if good_since is None and (m.first_fix is not None or (home and m.with_eph >= EPH_IN_CHIP)):
        good_since = now
      if good_since is not None and now - good_since > 15:
        break
  except KeyboardInterrupt:
    say("    提前結束")
  finally:
    if own is not None and own.procs:
      own.stop()
      say("    GPS 已關閉")
  m.summary()


def read_log(path: Path) -> None:
  import zstandard
  from openpilot.cereal import log
  global where
  where = f"{path.name}："
  section(f"log：{path.name}")
  dat = path.read_bytes()
  if dat.startswith(b"\x28\xb5\x2f\xfd"):
    dat = zstandard.ZstdDecompressor().stream_reader(dat, read_across_frames=True).read()
  m, notes, wall = Monitor(live=False), [], None
  try:
    for e in log.Event.read_multiple_bytes(dat, traversal_limit_in_words=2**63):
      try:
        w = e.which()
      except Exception:
        continue
      t = e.logMonoTime / 1e9
      if w == "initData":
        i = e.initData
        say(f"  {i.deviceType}，{i.gitBranch} {i.gitCommit[:7]}，錄製時的系統時間 {tw(datetime.fromtimestamp(i.wallTimeNanos / 1e9, UTC))}")
      elif w == "clocks":
        wall = e.clocks.wallTimeNanos / 1e9 - t
      elif w in ("logMessage", "errorLogMessage") and (note := interesting(getattr(e, w))) and note not in notes:
        notes.append(note)
      elif w in ("ubloxRaw", "ubloxGnss", "gpsLocationExternal", "gpsLocation"):
        m.feed(t, w, getattr(e, w), None if wall is None else wall + t)
  except Exception as e:
    say(f"  log 結尾不完整（{type(e).__name__}），已看完前面的部分")
  m.summary()
  for n in notes[-20:]:
    say(f"    {n}")


def main() -> int:
  ap = argparse.ArgumentParser(description="GPS / 校時 / 星曆檢查")
  ap.add_argument("--seconds", type=float, default=180)
  ap.add_argument("--home", action="store_true", help="在家測：GPS 沒開就暫時打開，測完關掉")
  ap.add_argument("--no-download", action="store_true")
  ap.add_argument("--gps-only", action="store_true")
  ap.add_argument("--log", type=Path, nargs="+")
  ap.add_argument("--out", type=Path, default=Path("/data/gps_check.txt") if Path("/data").is_dir() else Path("gps_check.txt"))
  args = ap.parse_args()

  if args.log:
    steps = [lambda p=p: read_log(p) for p in args.log]
  else:
    ublox = True
    try:
      ublox = check_device()
    except Exception as e:
      check(False, f"讀不到裝置資料：{type(e).__name__}: {e}")
    steps = [] if args.gps_only else [check_time] + ([lambda: check_ephemeris(not args.no_download)] if ublox else [])
    steps += [lambda: watch_gps(args.seconds, args.home)] + ([] if args.gps_only else [show_history])
  for step in steps:
    try:
      step()
    except KeyboardInterrupt:
      say("  略過")
    except Exception as e:   # 一項壞掉不影響其他項
      check(False, f"這一項檢查失敗：{type(e).__name__}: {e}")

  section("結果")
  for p in problems:
    say(f"  ✗ {p}")
  if not problems:
    say("  ✓ 沒有發現問題")
  try:
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n報告已存到 {args.out}")
  except OSError as e:
    print(f"\n報告存檔失敗：{e}")
  return 1 if problems else 0


if __name__ == "__main__":
  sys.exit(main())
