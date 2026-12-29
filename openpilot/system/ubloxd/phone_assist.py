"""dp - time and GPS ephemeris from the phone (opview), for when the comma has no internet of its own.

GET / POST :5088/api/opview/assist (dashy serverd) -> here -> files in /dev/shm -> timed (time) and pigeond (ephemeris).

  GET   {"time": "gps" | "net" | "ntp" | "phone" | "", "need_time": bool, "need_agps": bool}
  POST  {"unix_ms": int, "agps": base64 (optional)} -> 200 and the same as GET, or 400

The server is open to the whole LAN, so this only accepts what can't do harm: the time is only used while nothing else confirmed it,
and of the data only GPS ephemeris with a valid checksum reaches the ublox (UBX can also change its configuration).
"""
import base64
import binascii
import json
import os
import time
from datetime import datetime, UTC
from pathlib import Path

from openpilot.common.time_helpers import MAX_DATE, min_date, time_source
from openpilot.system.ubloxd import agps

TIME_FILE = Path("/dev/shm/dp_phone_time")
AGPS_FILE = Path("/dev/shm/dp_phone_agps")
MAX_BYTES = 16 * 1024
ENOUGH_SATS = 8


def _write(path: Path, data: bytes) -> None:
  tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
  tmp.write_bytes(data)
  tmp.replace(path)


def phone_time() -> datetime | None:
  """Now (UTC, naive) according to the phone."""
  try:
    return datetime.fromtimestamp(json.loads(TIME_FILE.read_text())["offset"] + time.monotonic(), UTC).replace(tzinfo=None)
  except (OSError, ValueError, KeyError, TypeError, OverflowError):
    return None


def _gps_eph(dat: bytes) -> list[bytes]:
  return [m for m in agps.split_messages(dat) if m.startswith(agps.MGA_GPS_EPH) and m[6] == 1 and 1 <= m[8] <= 32][:32]


def ephemeris(now: datetime) -> list[bytes]:
  try:
    return agps.usable(_gps_eph(AGPS_FILE.read_bytes()), now)
  except OSError:
    return []


def _now() -> datetime:
  """The system time, or the phone's while timed hasn't applied it yet."""
  t = phone_time()
  return t.replace(tzinfo=UTC) if t is not None and not time_source() else datetime.now(UTC)


def status() -> dict:
  source = time_source()
  return {"time": source, "need_time": source == "", "need_agps": len(ephemeris(_now())) < ENOUGH_SATS}


def handle(payload) -> tuple[int, dict]:
  unix_ms = payload.get("unix_ms") if isinstance(payload, dict) else None
  if not isinstance(unix_ms, int) or isinstance(unix_ms, bool):
    return 400, {"error": "unix_ms missing"}
  try:
    t = datetime.fromtimestamp(unix_ms / 1000, UTC).replace(tzinfo=None)
  except (ValueError, OverflowError, OSError):
    return 400, {"error": "bad unix_ms"}
  if not min_date() < t < MAX_DATE:
    return 400, {"error": "bad unix_ms"}
  dat = payload.get("agps")
  if dat is not None:
    if not isinstance(dat, str) or len(dat) > MAX_BYTES:
      return 400, {"error": "bad agps"}
    try:
      msgs = _gps_eph(base64.b64decode(dat, validate=True))
    except (binascii.Error, ValueError):
      return 400, {"error": "bad agps"}
    if msgs:
      _write(AGPS_FILE, b"".join(msgs))
  if not time_source():
    _write(TIME_FILE, json.dumps({"offset": unix_ms / 1000 - time.monotonic()}).encode())
  return 200, status()
