#!/usr/bin/env python3
"""GPS assistance data (ephemeris) for the ublox, printed to stdout as UBX messages.

dp - pigeond runs this in its own process: signing comma's request holds the GIL for ~3 s on the comma three, and pigeond has to
keep reading the tty. In order: u-blox with your own AssistNowToken, comma's proxy (registered devices only), then the public GPS
broadcast ephemeris (no account needed): what this device made last time, the copy herizon1054/opview-osm makes every hour, and when
that is out of date (GitHub is often hours late) straight from the source, see broadcast_eph.py.
"""
import os
import struct
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, UTC
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

PUBLIC_URL = "https://github.com/herizon1054/opview-osm/releases/download/agps/agps.ubx"
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=UTC)
WEEK_S = 604800
# requests and Api are imported where they are used: timed and dashy only need the parsing
EPH_VALID_S = 2 * 3600  # around toe
ENOUGH_SATS = 8
BROADCAST_FILE = Path("/dev/shm/dp_agps_broadcast")  # the last result of broadcast_eph
BROADCAST_RETRY_S = 600.
MGA_GPS_EPH = b"\xb5\x62\x13\x00\x44\x00"


def split_messages(dat: bytes) -> list[bytes]:
  """The UBX messages in dat with a valid checksum."""
  msgs = []
  i = 0
  while (i := dat.find(b"\xb5\x62", i)) >= 0 and i + 8 <= len(dat):
    end = i + 8 + struct.unpack_from("<H", dat, i + 4)[0]
    a = b = 0
    for x in dat[i + 2:end - 2]:
      a = (a + x) & 0xFF
      b = (b + a) & 0xFF
    if end <= len(dat) and dat[end - 2:end] == bytes((a, b)):
      msgs.append(dat[i:end])
      i = end
    else:
      i += 2
  return msgs


def usable(msgs: list[bytes], now: datetime) -> list[bytes]:
  """Without expired GPS ephemeris, and without MGA-INI: time from a server is a stale cache."""
  sow = (now - GPS_EPOCH).total_seconds() % WEEK_S
  out = []
  for m in msgs:
    if m[2:4] == b"\x13\x40":
      continue
    if m.startswith(MGA_GPS_EPH) and m[6] == 1:
      toe = struct.unpack_from("<H", m, 6 + 40)[0] * 16
      if abs((toe - sow + WEEK_S / 2) % WEEK_S - WEEK_S / 2) > EPH_VALID_S:
        continue
    out.append(m)
  return out


def from_ublox(token: str) -> bytes:
  import requests
  return _content(requests.get("https://online-live2.services.u-blox.com/GetOnlineData.ashx", params=urllib.parse.urlencode({
    'token': token,
    'gnss': 'gps,glo',
    'datatype': 'eph,alm,aux',
  }, safe=':,'), timeout=5))


def from_comma(dongle_id: str) -> bytes:
  from openpilot.common.api import Api
  api = Api(dongle_id)
  return _content(api.get(f"v1/{dongle_id}/assist", access_token=api.get_token(), timeout=5))


def from_public() -> bytes:
  import requests
  return _content(requests.get(PUBLIC_URL, timeout=15))


def from_file() -> bytes:
  return BROADCAST_FILE.read_bytes() if BROADCAST_FILE.exists() else b""


def from_broadcast() -> bytes:
  """A few MB: when what it has isn't enough, don't ask again for 10 minutes."""
  from openpilot.system.ubloxd import broadcast_eph
  if BROADCAST_FILE.exists() and 0 <= time.time() - BROADCAST_FILE.stat().st_mtime < BROADCAST_RETRY_S:
    return b""
  dat = broadcast_eph.get(datetime.now(UTC))
  tmp = BROADCAST_FILE.with_suffix(".tmp")
  tmp.write_bytes(dat)
  tmp.replace(BROADCAST_FILE)
  return dat


def _content(r) -> bytes:
  r.raise_for_status()
  return r.content


def fetch() -> bytes:
  from openpilot.system.athena.registration import UNREGISTERED_DONGLE_ID
  params = Params()
  sources = []
  if token := params.get('AssistNowToken'):
    sources.append(("u-blox", lambda: from_ublox(token)))
  if (dongle_id := params.get('DongleId')) not in (None, UNREGISTERED_DONGLE_ID):
    sources.append(("comma's AGPS proxy", lambda: from_comma(dongle_id)))
  sources += [("the last broadcast ephemeris", from_file), ("opview-osm", from_public), ("the broadcast ephemeris archives", from_broadcast)]
  few: list[bytes] = []
  for name, get in sources:
    try:
      msgs = usable(split_messages(get()), datetime.now(UTC))
      if len(msgs) >= ENOUGH_SATS:
        cloudlog.warning(f"AGPS: {len(msgs)} messages from {name}")
        return b"".join(msgs)
      cloudlog.warning(f"AGPS: only {len(msgs)} usable messages from {name}")
      few = max(few, msgs, key=len)
    except Exception as e:
      cloudlog.warning(f"AGPS: {name} failed: {e!r}")
  return b"".join(few)


def download() -> list[bytes]:
  """Called by pigeond. Empty when there is no data."""
  p = subprocess.run([sys.executable, "-m", "openpilot.system.ubloxd.agps"], cwd=BASEDIR, stdout=subprocess.PIPE, timeout=180, check=False)
  return split_messages(p.stdout)


if __name__ == "__main__":
  os.nice(10)
  sys.stdout.buffer.write(fetch())
