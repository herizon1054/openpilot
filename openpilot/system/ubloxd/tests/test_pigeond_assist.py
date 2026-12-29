import os
import struct
import tempfile
import time
import unittest
from datetime import datetime, timedelta, UTC
from pathlib import Path
from unittest import mock

from openpilot.system.ubloxd import agps, broadcast_eph, pigeond


def eph(sv: int, toe: datetime) -> bytes:
  sow = int((toe - agps.GPS_EPOCH).total_seconds() % agps.WEEK_S)
  return pigeond.add_ubx_checksum(agps.MGA_GPS_EPH + struct.pack("<BBB37xH26x", 1, 0, sv, sow // 16))


class TestPigeondAssist(unittest.TestCase):
  def test_needs_reinit(self):
    ubx = b"\xb5\x62\x01\x07\x00\x00\x08\x19"
    assert pigeond.needs_reinit(b"\x00" * 20)               # lost its config, wrong baudrate
    assert not pigeond.needs_reinit(ubx)
    assert not pigeond.needs_reinit(b"\x00\x01\x02" + ubx)  # tty buffer overflowed, starts in the middle of a message

  def _run(self, chunks, assist=()):
    pigeon = mock.Mock()
    pigeon.receive.side_effect = lambda: chunks.pop(0) if chunks else b""
    sleep = time.sleep
    with mock.patch.multiple(pigeond, TTYPigeon=lambda: pigeon, system_time_valid=lambda: True, time_source=lambda: "gps",
                             time_usable=lambda: True, send_time=mock.Mock()), \
         mock.patch.object(pigeond.agps, "download", side_effect=[list(assist)] if assist else SystemExit), \
         mock.patch.object(pigeond, "init") as init, mock.patch.object(pigeond.messaging, "SubMaster") as sm, \
         mock.patch.object(pigeond.messaging, "PubMaster") as pm, mock.patch.object(pigeond.time, "sleep", lambda s: sleep(min(s, 0.01))):
      sm.return_value.__getitem__.return_value.networkType = "wifi"
      pigeond.run_receiving(duration=0.3)
      return init.call_count, pm.return_value.send.call_count, [c.args[0] for c in pigeon.send_with_ack.call_args_list]

  def test_shutdown_always_turns_the_gps_off(self):
    for device, source, saves in (("tici", "gps", True), ("tici", "", False), ("tizi", "gps", False), ("mici", "gps", False)):
      for error in (None, TimeoutError(), OSError()):
        pigeon = mock.Mock()
        pigeon.wait_for_ack.side_effect = error
        with self.subTest(device, source=source, error=error), mock.patch.object(pigeond, "set_power") as power, \
             mock.patch.object(pigeond.HARDWARE, "get_device_type", return_value=device), \
             mock.patch.object(pigeond, "time_source", return_value=source), self.assertRaises(SystemExit):
          pigeond.deinitialize_and_exit(pigeon)
        power.assert_called_once_with(False)
        self.assertEqual(pigeon.wait_for_ack.called, saves)

  def test_overflow_does_not_restart_the_gps(self):
    assert self._run([b"\x00\x01\xb5\x62" + bytes(50)]) == (1, 1, [])
    assert self._run([bytes(50)]) == (2, 0, [])

  def test_assist_is_sent_once(self):
    now = datetime.now(UTC)
    fresh, old = eph(5, now), eph(6, now - timedelta(hours=3))
    assert self._run([], [fresh, old])[2] == [fresh]


class TestClock(unittest.TestCase):
  def test_time_usable(self):
    for valid, source, unreliable, expected in ((True, "", False, True), (True, "", True, False), (True, "ntp", True, True), (False, "ntp", False, False)):
      with self.subTest(valid=valid, source=source, unreliable=unreliable), \
           mock.patch.multiple(pigeond, system_time_valid=lambda v=valid: v, time_source=lambda s=source: s, Params=mock.DEFAULT) as m:
        m["Params"].return_value.get_bool.return_value = unreliable
        assert pigeond.time_usable() is expected

  def test_action(self):
    for sent, off, source, expected in ((None, 100, "", ""), (None, 100, "net", "send"), (100, 5000, "ntp", "restart"), (100, 101, "ntp", ""),
                                        (100, 5000, "gps", ""), (100, 5000, "", "")):
      with self.subTest(sent=sent, off=off, source=source), mock.patch.multiple(pigeond, time_source=lambda s=source: s, time_usable=lambda: True):
        w = pigeond.ClockWatch()
        w.sent, w.offset = sent, lambda o=off: o
        assert w.action() == expected
        assert w.action() == ""   # once a second


class FakeChip:
  """The parts of a u-blox M8 that enable_galileo needs. What isn't saved is lost in a reset."""
  def __init__(self, supported=True, enabled=False, saves=True, silent=False):
    self.supported, self.running, self.saved, self.saves, self.silent = supported, enabled, enabled, saves, silent
    self.out = b""
    self.log: list[str] = []
    self.last = 0.

  def frame(self, cls, payload):
    return pigeond.add_ubx_checksum(b"\xb5\x62" + cls + struct.pack("<H", len(payload)) + payload)

  def send(self, dat):
    assert pigeond.add_ubx_checksum(dat[:-2]) == dat and len(dat) == 8 + struct.unpack_from("<H", dat, 4)[0]
    if self.silent:
      return
    kind, payload, ack = dat[2:4], dat[6:-2], b"\x05\x01"
    if kind == b"\x06\x3e" and not payload:
      self.log.append("poll")
      # what the C3L answered on 2026-12-30: GPS, SBAS, Galileo, BeiDou, IMES, QZSS, GLONASS
      blocks = [(0, 8, 16, 1), (1, 1, 3, 1), (2, 4, 8, self.running), (3, 8, 16, 0), (4, 0, 8, 0), (5, 0, 3, 1), (6, 8, 14, 1)]
      blocks = [b for b in blocks if b[0] != 2 or self.supported]
      self.out += b"$GNTXT,noise\r\n" + self.frame(kind, bytes([0, 32, 32, len(blocks)]) + b"".join(
        struct.pack("<BBBBI", i, r, m, 0, 0x01010000 | on) for i, r, m, on in blocks))
      return
    if kind == b"\x06\x3e":
      self.log.append("enable")
      assert payload == bytes([0, 0, 255, 1, 2, 4, 8, 0, 1, 0, 1, 1])
      self.running = True
    elif kind == b"\x06\x09":
      self.log.append("save")
      clear, save, load, device = struct.unpack("<IIIB", payload)
      assert (clear, load, device) == (0, 0, 1) and not save & 1, "not the ports, not the flash"
      self.saved = self.running if self.saves else self.saved
    elif kind == b"\x06\x04":
      self.log.append("reset")
      assert payload == bytes(4)
      self.running, self.out = self.saved, b""
      return
    self.out += self.frame(ack, kind)

  def receive(self):
    dat, self.out = self.out[:7], self.out[7:]
    return dat

  wait_for_ack = pigeond.TTYPigeon.wait_for_ack
  send_with_ack = pigeond.TTYPigeon.send_with_ack


class TestGalileo(unittest.TestCase):
  def _enable(self, chip, device="tici", times=1):
    sleep = time.sleep
    with mock.patch.object(pigeond, "galileo_failed", False), mock.patch.object(pigeond, "init_baudrate") as baud, \
         mock.patch.object(pigeond.HARDWARE, "get_device_type", return_value=device), \
         mock.patch.object(pigeond.time, "sleep", lambda s: (chip.log.append(f"sleep {s}") if s > .1 else sleep(s))):
      for _ in range(times):
        pigeond.enable_galileo(chip)
    return chip.log, baud.call_count

  def test_turned_on(self):
    chip = FakeChip()
    assert self._enable(chip, times=2) == (["poll", "enable", "sleep 0.5", "save", "reset", "sleep 1.0", "poll", "poll"], 1)
    assert chip.running

  def test_left_alone(self):
    assert self._enable(FakeChip(enabled=True)) == (["poll"], 0)        # already on: no reset
    assert self._enable(FakeChip(supported=False)) == (["poll"], 0)     # firmware before 3.01
    for device in ("tizi", "mici"):
      assert self._enable(FakeChip(), device) == ([], 0)

  def test_failures_do_not_stop_the_gps(self):
    chip = FakeChip(saves=False)
    log, bauds = self._enable(chip, times=3)
    assert bauds == log.count("reset") == 1 and not chip.running   # not again when pigeond re-inits
    assert self._enable(FakeChip(silent=True)) == ([], 0)
    chip = FakeChip()
    with mock.patch.object(chip, "send_with_ack", side_effect=TimeoutError):
      assert self._enable(chip)[1] == 1   # port set up again, init_pigeon goes on


class TestAgps(unittest.TestCase):
  def test_split_and_usable(self):
    now = datetime(2026, 12, 27, 0, 30, tzinfo=UTC)   # just after the GPS week rollover
    ok, before, old = eph(1, now), eph(2, now - timedelta(hours=1)), eph(3, now - timedelta(hours=5))
    ini = pigeond.add_ubx_checksum(b"\xb5\x62\x13\x40\x18\x00" + bytes(24))
    broken = ok[:-1] + bytes([ok[-1] ^ 1])
    msgs = agps.split_messages(b"noise" + ok + broken + ini + before + old + ok[:20])
    assert msgs == [ok, ini, before, old]
    assert agps.usable(msgs, now) == [ok, before]
    assert agps.split_messages(b"<html>Not Found</html>") == []

  def _fetch(self, params, **sources):
    mocks = {k: mock.Mock(side_effect=[v]) for k, v in {"from_comma": b"", "from_file": b"", "from_public": b"", "from_broadcast": b"", **sources}.items()}
    with mock.patch.object(agps, "Params") as p, mock.patch.multiple(agps, **mocks):
      p.return_value.get.side_effect = params.get
      return agps.fetch(), [k for k, m in mocks.items() if m.called]

  def test_sources(self):
    now = datetime.now(UTC)
    public, comma, direct = (b"".join(eph(sv + first, now) for sv in range(10)) for first in (1, 11, 21))
    few, old = eph(1, now) + eph(2, now), b"".join(eph(sv, now - timedelta(hours=3)) for sv in range(1, 33))
    registered = {"DongleId": "0123456789abcdef"}
    for params in ({}, {"DongleId": "UnregisteredDevice"}):   # never bother comma
      assert self._fetch(params, from_public=public) == (public, ["from_file", "from_public"])
    assert self._fetch(registered, from_comma=comma) == (comma, ["from_comma"])
    for failed in (OSError(), b""):
      assert self._fetch(registered, from_comma=failed, from_public=public) == (public, ["from_comma", "from_file", "from_public"])
    # GitHub is late: get it from the source, and keep that for the next start
    for late in (old, few, OSError()):
      assert self._fetch({}, from_public=late, from_broadcast=direct) == (direct, ["from_file", "from_public", "from_broadcast"])
    assert self._fetch({}, from_file=direct) == (direct, ["from_file"])
    assert self._fetch({}, from_public=few, from_broadcast=OSError())[0] == few
    assert self._fetch({}, from_public=OSError(), from_broadcast=OSError())[0] == b""

  def test_broadcast_is_not_asked_too_often(self):
    with tempfile.TemporaryDirectory() as d, mock.patch.object(agps, "BROADCAST_FILE", Path(d) / "eph"), \
         mock.patch.object(broadcast_eph, "get", side_effect=[OSError(), b"", b"x"]) as get:
      with self.assertRaises(OSError):   # no network: again at the next attempt
        agps.from_broadcast()
      assert agps.from_broadcast() == agps.from_broadcast() == b"" and get.call_count == 2
      os.utime(agps.BROADCAST_FILE, (time.time() - 601,) * 2)
      assert agps.from_broadcast() == agps.from_file() == b"x"


if __name__ == "__main__":
  unittest.main()
