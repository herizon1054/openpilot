import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from dragonpilot.selfdrive.gpsd import gps_status as G


class TestOffroadGps(unittest.TestCase):
  def test_stops_after_ten_minutes(self):
    o = G.OffroadGps()
    self.assertTrue(o.wanted(False, True, 100, 0))
    self.assertTrue(o.wanted(False, True, 699, 0))
    self.assertFalse(o.wanted(False, True, 701, 0))
    self.assertFalse(o.wanted(False, True, 5000, 0))
    self.assertFalse(o.wanted(True, True, 5001, 0))    # 上路：由 started 決定
    self.assertTrue(o.wanted(False, True, 6000, 0))    # 熄火後重新算

  def test_stops_after_a_fix(self):
    o = G.OffroadGps()
    self.assertTrue(o.wanted(False, True, 100, 0))
    self.assertTrue(o.wanted(False, True, 160, 150))
    self.assertFalse(o.wanted(False, True, 181, 150))
    self.assertFalse(o.wanted(False, True, 190, 0))    # 關掉後不再開

  def test_already_located_when_parking(self):
    o = G.OffroadGps()
    o.wanted(True, True, 900, 50)
    self.assertTrue(o.wanted(False, True, 1000, 50))
    self.assertFalse(o.wanted(False, True, 1031, 50))

  def test_only_with_the_feature_on(self):
    o = G.OffroadGps()
    self.assertFalse(o.wanted(False, False, 0, 0))
    self.assertTrue(o.wanted(False, True, 9000, 0))    # 之後才打開：從那時開始算


class TestDevices(unittest.TestCase):
  def test_other_devices_only_run_the_gps_while_driving(self):
    from openpilot.system.manager import process_config as P
    params = mock.Mock()
    params.get_bool.return_value = True   # OSM/E2E on
    for device, ublox, offroad, onroad in (("tici", True, True, True), ("tizi", True, False, True), ("tizi", False, False, False),
                                           ("mici", True, False, True), ("mici", False, False, False)):
      with self.subTest(device=device, ublox=ublox), mock.patch.object(G.HARDWARE, "get_device_type", return_value=device), \
           mock.patch.object(P, "ublox_available", return_value=ublox), mock.patch.object(G, "_offroad", G.OffroadGps()):
        self.assertEqual((P.ublox(False, params, None), P.ublox(True, params, None)), (offroad, onroad))
        self.assertEqual((P.qcomgps(False, params, None), P.qcomgps(True, params, None)), (False, not ublox))


class TestGpsStatus(unittest.TestCase):
  def test_states(self):
    s = G.GpsStatus(0)
    def u(t, started=False, rx=True, fix=False, used=0, seen=0, acc=9.0):
      return s.update(t, started, rx, fix, used, seen, acc)
    self.assertEqual(u(1, rx=False)["state"], "idle")
    self.assertEqual(u(100, seen=3), {"state": "searching", "sats": 3})
    for t in range(101, 280):
      self.assertEqual(u(t, seen=3)["state"], "searching")
    self.assertEqual(u(281, seen=3)["state"], "failed")
    self.assertEqual(u(284, fix=True, used=13, acc=2.4), {"state": "fixed", "sats": 13, "acc": 2, "fix_start": 284})
    self.assertEqual(u(287, rx=False)["state"], "fixed")          # GPS 重開的短暫中斷
    self.assertEqual(u(310, rx=False), {"state": "off_fixed"})
    self.assertEqual(u(1000, started=True, rx=False), {"state": "searching", "sats": 0})   # 上路，GPS 還沒開
    self.assertEqual(u(1003, started=True, seen=2), {"state": "searching", "sats": 2})
    self.assertEqual(u(1010, started=True, fix=True, used=5)["fix_start"], 1010)
    self.assertEqual(u(1012, started=True, seen=1), {"state": "searching", "sats": 1})     # 進隧道：重新計時
    self.assertEqual(u(1060, rx=False), {"state": "off_failed"})

  def test_gps_without_a_satellite_count(self):
    s = G.GpsStatus(0)
    self.assertEqual(s.update(1, True, True, False, 0, None, 500), {"state": "searching", "sats": None})
    self.assertEqual(s.update(2, True, True, True, 0, None, 4), {"state": "fixed", "sats": None, "acc": 4, "fix_start": 2})

  def test_no_data_while_driving_becomes_failed(self):
    s = G.GpsStatus(0)
    self.assertEqual(s.update(10, True, False, False, 0, 0, 0)["state"], "searching")
    self.assertEqual(s.update(200, True, False, False, 0, 0, 0)["state"], "failed")

  def test_run(self):
    import openpilot.cereal.messaging as messaging
    with TemporaryDirectory() as d, mock.patch.object(G, "STATUS_FILE", Path(d) / "s"):
      self.assertEqual(G.read(), {})
      with mock.patch("openpilot.common.gps.get_gps_location_service", return_value="gpsLocationExternal"):
        threading.Thread(target=G.run, daemon=True).start()
        pm = messaging.PubMaster(["gpsLocationExternal", "ubloxGnss"])
        seen = []
        for i in range(60):
          m = messaging.new_message("ubloxGnss", valid=True)
          sats = m.ubloxGnss.init("satReport").init("svs", 4)
          for k, x in enumerate(sats):
            x.cno = 30 if k else 0
          pm.send("ubloxGnss", m)
          m = messaging.new_message("gpsLocationExternal", valid=True)
          m.gpsLocationExternal.hasFix, m.gpsLocationExternal.satelliteCount, m.gpsLocationExternal.horizontalAccuracy = i > 25, 7, 3.2
          pm.send("gpsLocationExternal", m)
          time.sleep(0.1)
          x = G.read()
          x.pop("fix_start", None)
          if x and x not in seen:
            seen.append(x)
      self.assertEqual(seen, [{"state": "searching", "sats": 3}, {"state": "fixed", "sats": 7, "acc": 3}], json.dumps(seen))


if __name__ == "__main__":
  unittest.main()
