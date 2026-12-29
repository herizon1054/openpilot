import threading
import time
import unittest
from unittest import mock

from openpilot.system.ubloxd import pigeond


class TestPigeondAssist(unittest.TestCase):
  def test_assist_available(self):
    for params, expected in (({}, False), ({"DongleId": "UnregisteredDevice"}, False), ({"DongleId": "0123456789abcdef"}, True),
                             ({"DongleId": "UnregisteredDevice", "AssistNowToken": "x"}, True)):
      with self.subTest(params):
        assert pigeond.assist_available(params) is expected

  def test_needs_reinit(self):
    ubx = b"\xb5\x62\x01\x07\x00\x00\x08\x19"
    assert pigeond.needs_reinit(b"\x00" * 20)               # lost its config, wrong baudrate
    assert not pigeond.needs_reinit(ubx)
    assert not pigeond.needs_reinit(b"\x00\x01\x02" + ubx)  # tty buffer overflowed, starts in the middle of a message

  def _run(self, chunks, dongle_id):
    pigeon = mock.Mock()
    pigeon.receive.side_effect = lambda: chunks.pop(0) if chunks else b""
    params = mock.Mock()
    params.get.side_effect = {"DongleId": dongle_id}.get
    download = threading.Event()
    sleep = time.sleep
    with mock.patch.multiple(pigeond, TTYPigeon=lambda: pigeon, Params=lambda: params, system_time_valid=lambda: True,
                             get_assistnow_messages=lambda: download.set() or [], send_time=mock.Mock()), \
         mock.patch.object(pigeond, "init") as init, mock.patch.object(pigeond.messaging, "SubMaster") as sm, \
         mock.patch.object(pigeond.messaging, "PubMaster") as pm, mock.patch.object(pigeond.time, "sleep", lambda s: sleep(min(s, 0.01))):
      sm.return_value.__getitem__.return_value.networkType = "wifi"
      pigeond.run_receiving(duration=0.3)
      return init.call_count, pm.return_value.send.call_count, download.is_set()

  def test_overflow_does_not_restart_the_gps(self):
    assert self._run([b"\x00\x01\xb5\x62" + bytes(50)], "UnregisteredDevice") == (1, 1, False)
    assert self._run([bytes(50)], "0123456789abcdef") == (2, 0, True)


if __name__ == "__main__":
  unittest.main()
