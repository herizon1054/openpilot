import base64
import struct
import time
import unittest
from datetime import datetime, timedelta, UTC
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from openpilot.system import timed
from openpilot.system.ubloxd import agps, phone_assist, pigeond


def eph(sv: int, toe: datetime) -> bytes:
  sow = int((toe - agps.GPS_EPOCH).total_seconds() % agps.WEEK_S)
  return pigeond.add_ubx_checksum(agps.MGA_GPS_EPH + struct.pack("<BBB37xH26x", 1, 0, sv, sow // 16))


class TestPhoneAssist(unittest.TestCase):
  def setUp(self):
    d = TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.source = ""
    for m, kw in ((phone_assist, {"TIME_FILE": Path(d.name) / "t", "AGPS_FILE": Path(d.name) / "a", "time_source": lambda: self.source}),
                  (timed, {"time_source": lambda: self.source, "confirm_time": self.confirm})):
      p = mock.patch.multiple(m, **kw)
      p.start()
      self.addCleanup(p.stop)

  def confirm(self, source):
    self.source = source

  def post(self, now, msgs=None):
    p = {"unix_ms": int(now.timestamp() * 1000)}
    if msgs is not None:
      p["agps"] = base64.b64encode(b"".join(msgs)).decode()
    return phone_assist.handle(p)

  def test_time_and_ephemeris(self):
    now = datetime.now(UTC) + timedelta(days=3)   # the comma's clock is 3 days behind
    assert phone_assist.status() == {"time": "", "need_time": True, "need_agps": True}
    msgs = [eph(i, now) for i in range(1, 11)]
    assert self.post(now, msgs) == (200, {"time": "", "need_time": True, "need_agps": False})
    assert abs(phone_assist.phone_time().replace(tzinfo=UTC) - now) < timedelta(seconds=1)
    with mock.patch.object(timed, "set_time") as st:
      timed.use_phone_time()
      timed.use_phone_time()
      st.assert_called_once()
      assert abs(st.call_args.args[0].replace(tzinfo=UTC) - now) < timedelta(seconds=1)
    assert self.source == "phone"
    assert phone_assist.ephemeris(now) == msgs
    assert phone_assist.ephemeris(now + timedelta(hours=3)) == []

  def test_confirmed_time_wins(self):
    self.source = "ntp"
    self.post(datetime.now(UTC) + timedelta(days=3))
    assert phone_assist.phone_time() is None
    with mock.patch.object(timed, "set_time") as st:
      timed.use_phone_time()
      st.assert_not_called()

  def test_only_gps_ephemeris_is_accepted(self):
    now = datetime.now(UTC)
    ok = eph(5, now)
    cfg = pigeond.add_ubx_checksum(b"\xb5\x62\x06\x04\x04\x00\x00\x00\x08\x00")      # stops the GNSS
    ini = pigeond.add_ubx_checksum(b"\xb5\x62\x13\x40\x18\x00" + bytes(24))
    assert self.post(now, [cfg, ini, ok, eph(77, now)])[0] == 200
    assert phone_assist.ephemeris(now) == [ok]
    self.post(now, [cfg])   # nothing useful: keeps what it had
    assert phone_assist.ephemeris(now) == [ok]

  def test_bad_requests(self):
    good = int(time.time() * 1000)
    for p in (None, [], {}, {"unix_ms": True}, {"unix_ms": 0}, {"unix_ms": 10**30}, {"unix_ms": good, "agps": 5}, {"unix_ms": good, "agps": "%%"},
              {"unix_ms": good, "agps": "A" * 20000}):
      with self.subTest(str(p)[:40]):
        assert phone_assist.handle(p)[0] == 400
    assert phone_assist.phone_time() is None


if __name__ == "__main__":
  unittest.main()
