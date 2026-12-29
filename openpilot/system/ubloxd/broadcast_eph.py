"""dp - GPS broadcast ephemeris (RINEX) from the public IGS archives -> u-blox UBX-MGA-GPS-EPH, on the device itself.

For devices comma's AGPS proxy refuses (not registered), when the hourly copy in herizon1054/opview-osm is out of date: GitHub often
runs scheduled jobs hours late, and ephemeris is only good for 2 hours around its toe. No account needed:
  1. BKG (IGS data center) BRDC00WRD_S / _R, stations worldwide merged, updated all day
  2. NOAA CORS brdcDDD0.YYn.gz
Only imported by agps.py in its own process. urls, parse_rinex, sane, pick, ubx and mga_gps_eph are the same as in opview-osm's
build_agps.py: change both.
"""
import gzip
import io
import math
import re
import struct
import time
from datetime import UTC, datetime, timedelta

from openpilot.common.swaglog import cloudlog

GPS_EPOCH = datetime(1980, 1, 6, tzinfo=UTC)
LEAP_S = 18
WEEK_S = 604800
MIN_SATS = 8
GOOD_SATS = 30          # enough, don't look in more files
REQUEST_TIMEOUT_S = 15
BUDGET_S = 90.          # for all files together
MAX_BYTES = 32 * 1024 * 1024
MAX_AGE_S = 2 * 3600    # |now - toe|
URA_M = (2.4, 3.4, 4.85, 6.85, 9.65, 13.65, 24.0, 48.0, 96.0, 192.0, 384.0, 768.0, 1536.0, 3072.0, 6144.0)
FIELDS = ("af0", "af1", "af2", "iode", "crs", "dn", "m0", "cuc", "e", "cus", "sqrta", "toe", "cic", "omega0", "cis",
          "i0", "crc", "omega", "omegadot", "idot", "l2codes", "week", "l2p", "acc", "health", "tgd", "iodc", "ttx", "fit")


def urls(now: datetime) -> list[str]:
  out = []
  for day in (now, now - timedelta(days=1)):   # UTC 換日後，今天的檔案還很小，前一天的也要
    y, d = day.strftime("%Y"), day.strftime("%j")
    out += [f"https://igs.bkg.bund.de/root_ftp/IGS/BRDC/{y}/{d}/BRDC00WRD_{k}_{y}{d}0000_01D_MN.rnx.gz" for k in "SR"]
  for day in (now, now - timedelta(days=1)):
    y, d, yy = day.strftime("%Y"), day.strftime("%j"), day.strftime("%y")
    out += [f"{b}/rinex/{y}/{d}/brdc{d}0.{yy}n.gz" for b in ("https://noaa-cors-pds.s3.amazonaws.com", "https://geodesy.noaa.gov/corsdata")]
  return out


def read(url: str, deadline: float) -> str:
  import requests
  with requests.get(url, timeout=REQUEST_TIMEOUT_S, stream=True, headers={"User-Agent": "opview-osm-agps", "Accept-Encoding": "identity"}) as r:
    r.raise_for_status()
    dat = bytearray()
    for chunk in r.iter_content(64 * 1024):
      dat += chunk
      if len(dat) > MAX_BYTES or time.monotonic() > deadline:
        raise ValueError("too large or too slow")
  if dat.startswith(b"\x1f\x8b"):
    with gzip.open(io.BytesIO(dat)) as f:
      text = f.read(MAX_BYTES + 1)
  else:   # some servers label .gz files as Content-Encoding: gzip, requests has already unpacked those
    text = bytes(dat)
  if len(text) > MAX_BYTES:
    raise ValueError("too large")
  return text.decode("ascii", "replace")


def gps_seconds(t: datetime) -> float:
  return (t - GPS_EPOCH).total_seconds()


def parse_rinex(text: str) -> list[dict]:
  """RINEX 2 / 3 / 4 導航檔裡的 GPS LNAV"""
  lines = text.splitlines()
  version = float(lines[0][:9])
  start = next(i for i, line in enumerate(lines) if line[60:].startswith("END OF HEADER")) + 1
  # 數值欄位寬 19：第一行從第 22（RINEX 2）/ 23 欄開始，後面 7 行從第 3 / 4 欄開始
  first, cont = (22, 3) if version < 3 else (23, 4)
  head = re.compile(r"^ ?\d{1,2} +\d{1,2} " if version < 3 else r"^G\d\d \d{4} ")
  out = []
  i = start
  while i + 7 < len(lines):
    line = lines[i]
    if not head.match(line) or (version >= 4 and not re.match(r"^> EPH G\d\d LNAV", lines[i - 1])):
      i += 1
      continue
    raw = [line[first + 19 * k:first + 19 * (k + 1)] for k in range(3)]
    raw += [lines[i + n][cont + 19 * k:cont + 19 * (k + 1)] for n in range(1, 8) for k in range(4)]
    try:
      if version < 3:
        p = line[:22].split()
        year = int(p[1])
        epoch = datetime(year + (2000 if year < 80 else 1900), *map(int, p[2:6]), int(float(p[6])), tzinfo=UTC)
        prn = int(p[0])
      else:
        prn = int(line[1:3])
        epoch = datetime(*map(int, line[4:23].split()), tzinfo=UTC)
      v = [float(x.strip().upper().replace("D", "E") or 0) for x in raw]
    except (ValueError, IndexError):
      i += 1
      continue
    eph = dict(zip(FIELDS, v, strict=False))
    eph["prn"] = prn
    eph["toc"] = gps_seconds(epoch) % WEEK_S   # RINEX 的 GPS 時刻就是 GPS 時間
    eph["toe_abs"] = eph["week"] * WEEK_S + eph["toe"]
    out.append(eph)
    i += 8
  return out


def sane(e: dict) -> bool:
  a = e["sqrta"] ** 2
  return 1 <= e["prn"] <= 32 and e["health"] == 0 and 26.0e6 < a < 27.1e6 and 0 <= e["e"] < 0.05 and \
    0.85 < e["i0"] < 1.05 and abs(e["af0"]) < 2e-3 and 0 <= e["toe"] < WEEK_S and (int(e["iodc"]) & 0xFF) == int(e["iode"])


def pick(ephs: list[dict], now_gps: float) -> dict[int, dict]:
  """每顆衛星取 toe 最新、而且現在有效的那一筆（最新的能用最久）。最新一筆不健康的衛星不用。"""
  best: dict[int, dict] = {}
  for e in ephs:
    if abs(e["toe_abs"] - now_gps) <= MAX_AGE_S and (e["prn"] not in best or (e["toe_abs"], e["ttx"]) > (best[e["prn"]]["toe_abs"], best[e["prn"]]["ttx"])):
      best[e["prn"]] = e
  return {p: e for p, e in sorted(best.items()) if sane(e)}


def ubx(cls: int, mid: int, payload: bytes) -> bytes:
  body = struct.pack("<BBH", cls, mid, len(payload)) + payload
  a = b = 0
  for x in body:
    a = (a + x) & 0xFF
    b = (b + a) & 0xFF
  return b"\xb5\x62" + body + bytes((a, b))


def mga_gps_eph(e: dict) -> bytes:
  """UBX-MGA-GPS-EPH（0x13 0x00，type 1，68 bytes）。數值比例和 GPS 導航電文（IS-GPS-200）相同，角度單位是半圓。"""
  def s(name: str, exp: int, angle: bool = False) -> int:
    v = e[name] / math.pi if angle else e[name]
    return round(v * 2.0 ** -exp)
  ura = next((i for i, m in enumerate(URA_M) if e["acc"] <= m), 15)
  payload = struct.pack("<BBBxBBBbHHxbhihhihhIIHhihhiiihxx",
                        1, 0, e["prn"], int(e["fit"] > 4), ura, int(e["health"]), s("tgd", -31), int(e["iodc"]), round(e["toc"] / 16),
                        s("af2", -55), s("af1", -43), s("af0", -31), s("crs", -5), s("dn", -43, True), s("m0", -31, True),
                        s("cuc", -29), s("cus", -29), s("e", -33), s("sqrta", -19), round(e["toe"] / 16), s("cic", -29),
                        s("omega0", -31, True), s("cis", -29), s("crc", -5), s("i0", -31, True), s("omega", -31, True),
                        s("omegadot", -43, True), s("idot", -43, True))
  assert len(payload) == 68
  return ubx(0x13, 0x00, payload)


def get(now: datetime) -> bytes:
  """The ephemeris valid now, one UBX message per healthy satellite. Empty when the files don't have enough, OSError when there are none."""
  now_gps = gps_seconds(now) + LEAP_S
  deadline = time.monotonic() + BUDGET_S
  ephs: list[dict] = []
  best: dict[int, dict] = {}
  for url in urls(now):
    if time.monotonic() > deadline:
      break
    try:
      ephs += parse_rinex(read(url, deadline))
    except Exception as e:
      cloudlog.warning(f"AGPS: {url} failed: {e!r}")
      continue
    best = pick(ephs, now_gps)
    cloudlog.warning(f"AGPS: {len(best)} satellites after {url}")
    if len(best) >= GOOD_SATS:
      break
  if not ephs:
    raise OSError("no broadcast ephemeris file")
  return b"".join(map(mga_gps_eph, best.values())) if len(best) >= MIN_SATS else b""
