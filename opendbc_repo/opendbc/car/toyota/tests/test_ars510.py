import unittest

from opendbc.can import CANPacker
from opendbc.car import gen_empty_fingerprint
from opendbc.car.toyota.ars510 import RADAR_BUS, lat_dist_wrapped
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR

# ACC_TARGET_2 frames from ars510-radar's tests by Seb (@ds-sebastian), MIT, see ars510.py: one with LAT_DIST wrapped (a target far to the left), one not
WRAPPED = bytes.fromhex("AD026580F2E8C550")
NOT_WRAPPED = bytes.fromhex("A64297BA611C0550")


def get_RI(car):
  return CarInterface.RadarInterface(CarInterface.get_params(car, gen_empty_fingerprint(), [], False, False, False))


class TestArs510Radar(unittest.TestCase):
  def setUp(self):
    self.RI = get_RI(CAR.TOYOTA_RAV4_TSS2_2023)
    self.packer = CANPacker("toyota_tss2_ars510")
    self.n = 0

  def msgs(self, cycle, state=5, present=1, target_id=7, long_dist=35.0, lat_dist=-1.2, rel_speed=-2.5, raw_2=None, fault=None):
    c = self.n % 16 if raw_2 is None else raw_2[1] >> 4  # a recorded frame brings its own counter
    self.n += 1
    t1 = self.packer.make_can_msg("ACC_TARGET_1", RADAR_BUS, {"COUNTER": c, "STATE": state, "TARGET_ID": target_id, "REL_SPEED": rel_speed})
    t2 = self.packer.make_can_msg("ACC_TARGET_2", RADAR_BUS, {"COUNTER": c, "PRESENT": present, "LONG_DIST": long_dist, "LAT_DIST": lat_dist})
    t3 = self.packer.make_can_msg("ACC_TARGET_3", RADAR_BUS, {"COUNTER": c, "TIMESTAMP": cycle})
    if raw_2 is not None:
      t2 = (t2[0], raw_2, t2[2])
    event = [] if fault is None else [self.packer.make_can_msg("EVENT_STATE", RADAR_BUS, {"RADAR_FAULT": fault})]
    return event + [t1, t2, t3]

  def batch(self, msgs):
    return [(int(self.n * 2e7), msgs)]  # 50 Hz

  def frames(self, cycle, **kw):
    return self.batch(self.msgs(cycle, **kw))

  def run_cycles(self, n_frames, **kw):
    # 50 Hz frames, a new radar cycle every third frame (60 ms)
    return [self.RI.update(self.frames(1 + i // 3, **kw)) for i in range(n_frames)]

  def test_only_radar_acc_cars(self):
    for car in (CAR.TOYOTA_RAV4_TSS2_2022, CAR.TOYOTA_RAV4_TSS2_2023, CAR.TOYOTA_CHR_TSS2, CAR.TOYOTA_YARIS):
      self.assertIsNotNone(get_RI(car).ars510, car)
    # the adas radar's tracks are 0x180-0x19f on bus 1: those cars keep upstream's parser
    self.assertIsNone(get_RI(CAR.TOYOTA_RAV4_TSS2).ars510)

  def test_silent_radar_is_upstream_radarless(self):
    # booting (frames start up to ~1.7 s after first CAN) or not wired: empty reports at RadarInterfaceBase's 20 Hz,
    # no error, so radarState stays valid and openpilot drives on vision leads as it does upstream
    out = [self.RI.update([(int(i * 1e7), [])]) for i in range(1, 101)]
    reports = [r for r in out if r is not None]
    self.assertEqual(len(reports), 19)  # 20 Hz after the SILENT_UPDATES grace
    self.assertTrue(all(len(r.points) == 0 and not r.errors.canError for r in reports))

  def test_radar_stops_mid_drive(self):
    self.run_cycles(30)
    out = [self.RI.update([(int(1e9 + i * 1e7), [])]) for i in range(1, 51)]
    reports = [r for r in out if r is not None]
    self.assertEqual(len(reports), 9)  # 20 Hz once SILENT_UPDATES pass, never a stale target
    self.assertTrue(all(len(r.points) == 0 for r in reports))

  def test_one_report_per_radar_cycle(self):
    out = self.run_cycles(60)
    self.assertEqual(sum(r is not None for r in out), 20)  # never the radarless fallback in between

  def test_target_point(self):
    reports = [r for r in self.run_cycles(30) if r is not None]
    pt = reports[-1].points[0]
    self.assertFalse(reports[-1].errors.canError)
    self.assertEqual(pt.trackId, 0)  # ours, not the radar's TARGET_ID
    self.assertAlmostEqual(pt.dRel, 35.0, places=2)
    self.assertAlmostEqual(pt.yRel, -1.2, places=2)
    self.assertAlmostEqual(pt.vRel, -2.5, places=2)

  def test_idle_or_absent_target_publishes_nothing(self):
    for kw in ({"state": 1}, {"present": 0}):
      reports = [r for r in self.run_cycles(30, **kw) if r is not None]
      self.assertTrue(reports)
      self.assertTrue(all(len(r.points) == 0 for r in reports), kw)

  def track_ids(self, n_frames, first_cycle, **kw):
    out = [self.RI.update(self.frames(first_cycle + i // 3, **kw)) for i in range(n_frames)]
    return {r.points[0].trackId for r in out if r is not None and len(r.points)}

  def test_new_track_on_switch_or_gap(self):
    # the radar reuses TARGET_ID, and radard keys its Kalman filters on trackId
    self.assertEqual(self.track_ids(30, 1, target_id=7), {0})  # a steady target keeps its track
    self.assertEqual(self.track_ids(30, 100, target_id=9), {1})  # the radar switched target
    self.assertEqual(self.track_ids(30, 200, state=1), set())  # target lost
    self.assertEqual(self.track_ids(30, 300, target_id=9), {2})  # the same number after a gap is a new track

  def test_fault_flag(self):
    def last(n_frames, first_cycle, **kw):
      return [r for r in [self.RI.update(self.frames(first_cycle + i // 3, **kw)) for i in range(n_frames)] if r is not None][-1]

    self.assertEqual(len(last(30, 1).points), 1)
    # one flagged cycle is what the radar sends at power-up: ignored
    r = self.RI.update(self.frames(100, fault=1))
    self.assertFalse(r.errors.radarUnavailableTemporary)
    self.assertEqual(len(r.points), 1)
    # held, it is a blocked radar: no target is trusted
    r = last(30, 200, fault=1)
    self.assertTrue(r.errors.radarUnavailableTemporary)
    self.assertEqual(len(r.points), 0)
    r = last(30, 300, fault=0)
    self.assertFalse(r.errors.radarUnavailableTemporary)
    self.assertEqual(len(r.points), 1)

  def test_frames_from_different_cycles_are_not_mixed(self):
    self.run_cycles(30)
    # a new cycle's ACC_TARGET_1 and _3 land in one batch, its ACC_TARGET_2 in the next: 35 m is the old cycle's distance
    t1, t2, t3 = self.msgs(100, long_dist=80.0, rel_speed=5.0)
    self.assertIsNone(self.RI.update(self.batch([t1, t3])))
    self.assertIsNone(self.RI.update(self.batch([t2])))
    r = self.RI.update(self.frames(100, long_dist=80.0, rel_speed=5.0))
    self.assertAlmostEqual(r.points[0].dRel, 80.0, places=2)
    self.assertAlmostEqual(r.points[0].vRel, 5.0, places=2)

  def test_lateral_wrap(self):
    self.assertTrue(lat_dist_wrapped(WRAPPED))
    self.assertFalse(lat_dist_wrapped(NOT_WRAPPED))
    yrel = {}
    for name, raw in (("wrapped", WRAPPED), ("not", NOT_WRAPPED)):
      self.setUp()
      yrel[name] = self.RI.update(self.frames(1, raw_2=raw)).points[0].yRel
    self.assertGreater(yrel["wrapped"], 20.95)  # beyond what 12 bits can hold: the hidden 13th bit was restored
    self.assertLessEqual(yrel["not"], 20.95)


if __name__ == "__main__":
  unittest.main()
