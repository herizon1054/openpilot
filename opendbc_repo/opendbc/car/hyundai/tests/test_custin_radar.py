"""dp - Hyundai Custin front radar (0x238 on bus 1), alone and together with ESCC (0x2AB)."""
import subprocess
import sys
import unittest
from unittest import mock

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint
from opendbc.car.hyundai import interface as hyundai_interface
from opendbc.car.hyundai.custin_radar import CUSTIN_MIN_HITS, CUSTIN_RADAR_ADDRS, CustinRadar
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, DBC, HyundaiFlags, HyundaiSafetyFlags
from opendbc.car.structs import car
from opendbc.safety import ALTERNATIVE_EXPERIENCE

CUSTIN = CAR.HYUNDAI_CUSTIN_1ST_GEN
ELANTRA = (CAR.HYUNDAI_ELANTRA_2021, CAR.HYUNDAI_ELANTRA_HEV_2021)  # same radar, see HyundaiFlags.CUSTIN_RADAR
CUSTIN_RADAR_CARS = (CUSTIN, *ELANTRA)
RADAR = (1, 0x238)
ESCC = (0, 0x2AB)
MANDO = (1, 0x500)
PRIMARY = CUSTIN_RADAR_ADDRS[0]


def get_params(*msgs, candidate=CUSTIN, alpha_long=True):
  fingerprint = gen_empty_fingerprint()
  for bus, addr in msgs:
    fingerprint[bus][addr] = 8
  return CarInterface.get_params(candidate, fingerprint, [], alpha_long=alpha_long, is_release=False, docs=False)


class Can:
  """card's 100 Hz CAN batches: wheel speeds at 50 Hz, the radar at 33 Hz, 0x2AB at 50 Hz"""

  def __init__(self, CP):
    self.RI = CarInterface.RadarInterface(CP)
    self.radar = CANPacker("custin_radar")
    self.pt = CANPacker("hyundai_can_generated")
    self.escc = CANPacker("hyundai_escc")
    self.i = 0

  def step(self, targets=None, v_ego=20., escc=None, addrs=CUSTIN_RADAR_ADDRS):
    """targets: {addr: (LONG_DIST, LAT_DIST, V_ABS, SCORE)}, None = the radar sends nothing"""
    frames = []
    if self.i % 2 == 0:
      frames.append(self.pt.make_can_msg("WHL_SPD11", 0, dict.fromkeys(("WHL_SPD_FL", "WHL_SPD_FR", "WHL_SPD_RL", "WHL_SPD_RR"), v_ego * 3.6)))
      if escc is not None:
        frames.append(self.escc.make_can_msg("ESCC", 0, {"ACC_ObjStatus": 1, "ACC_ObjDist": escc, "ACC_ObjRelSpd": -1.}))
    if targets is not None and self.i % 3 == 0:
      for addr in addrs:
        d, y, v, score = targets.get(addr, (0., 0., 0., 0))
        frames.append(self.radar.make_can_msg(f"RADAR_TRACK_{addr:x}", 1, {"LONG_DIST": d, "LAT_DIST": y, "V_ABS": v, "SCORE": score}))
    self.i += 1
    return self.RI.update([(self.i * 10_000_000, frames)])

  def run(self, n, *args, **kwargs):
    return [rr for rr in (self.step(*args, **kwargs) for _ in range(n)) if rr is not None]


class TestCustinDetection(unittest.TestCase):
  def test_only_these_cars_have_the_flag(self):
    self.assertEqual({c for c in CAR if c.config.flags & HyundaiFlags.CUSTIN_RADAR}, set(CUSTIN_RADAR_CARS))
    self.assertEqual({c for c in CAR if DBC[c].get(Bus.radar) == "custin_radar"}, set(CUSTIN_RADAR_CARS))

  def test_flag_bit_is_free(self):
    others = [f for f in HyundaiFlags if f != HyundaiFlags.CUSTIN_RADAR]
    self.assertFalse(any(f & HyundaiFlags.CUSTIN_RADAR for f in others))
    self.assertLess(HyundaiFlags.CUSTIN_RADAR, 2 ** 32)  # CarParams.flags is UInt32

  def test_other_cars_do_not_import_the_parser(self):
    code = ("import sys; from opendbc.car import gen_empty_fingerprint; from opendbc.car.hyundai.interface import CarInterface as CI; "
            "from opendbc.car.hyundai.values import CAR; f = gen_empty_fingerprint(); f[1][0x500] = f[1][0x238] = 8; "
            "[CI.RadarInterface(CI.get_params(c, f, [], True, False, False)) for c in CAR if c not in "
            "(CAR.HYUNDAI_CUSTIN_1ST_GEN, CAR.HYUNDAI_ELANTRA_2021, CAR.HYUNDAI_ELANTRA_HEV_2021)]; "
            "assert not any('custin' in m for m in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": ":".join(p for p in sys.path if p)})

  def test_radar_and_escc_combinations(self):
    for alpha_long in (False, True):
      for msgs, unavailable, escc, escc_lead in (
        ((), True, False, False),
        ((MANDO,), True, False, False),       # its 0x500 is not this car's radar
        ((RADAR,), False, False, False),
        ((ESCC,), False, True, True),         # only the interceptor's single lead
        ((ESCC, RADAR), False, True, False),  # the car's own radar wins
      ):
        with self.subTest(alpha_long=alpha_long, msgs=msgs):
          CP = get_params(*msgs, alpha_long=alpha_long)
          self.assertEqual(CP.radarUnavailable, unavailable)
          self.assertEqual(bool(CP.flags & HyundaiFlags.ESCC), escc)
          self.assertEqual(bool(CP.flags & HyundaiFlags.ESCC_LEAD), escc_lead)
          self.assertEqual(CP.openpilotLongitudinalControl, alpha_long)
          self.assertEqual(bool(CP.safetyConfigs[-1].safetyParam & HyundaiSafetyFlags.ESCC), escc)
          RI = CarInterface.RadarInterface(CP)
          self.assertEqual(isinstance(RI.custin, CustinRadar), RADAR in msgs)

  def test_stock_radar_is_only_disabled_for_op_long_without_escc(self):
    for msgs, alpha_long, disabled in (((RADAR,), True, True), ((RADAR,), False, False),
                                       ((ESCC, RADAR), True, False), ((ESCC,), True, False), ((ESCC, RADAR), False, False)):
      with self.subTest(msgs=msgs, alpha_long=alpha_long), mock.patch.object(hyundai_interface, "disable_ecu") as disable_ecu:
        CarInterface.init(get_params(*msgs, alpha_long=alpha_long), None, None)
        self.assertEqual([c.kwargs["addr"] for c in disable_ecu.call_args_list], [0x7d0] if disabled else [])


class TestCustinLateral(unittest.TestCase):
  def test_params(self):
    CP = get_params(RADAR)
    self.assertAlmostEqual(CP.steerActuatorDelay, .33, places=4)
    self.assertAlmostEqual(CP.lateralTuning.torque.latAccelFactor, 2.85 * 409 / 384, places=3)
    self.assertAlmostEqual(CP.lateralTuning.torque.friction, .082 * 384 / 409, places=4)

  def test_elantra_keeps_its_own(self):
    for candidate in ELANTRA:
      CP = get_params(RADAR, candidate=candidate)
      self.assertAlmostEqual(CP.steerActuatorDelay, .1, places=4)
      self.assertNotAlmostEqual(CP.lateralTuning.torque.latAccelFactor, 3.036, places=2)


class TestCustinAlkaLong(unittest.TestCase):
  """ALKA with openpilot longitudinal: Custin only, and openpilot arms exactly when panda does"""

  def test_param_is_custin_with_op_long_only(self):
    for candidate in CAR:
      for alpha_long in (False, True):
        CP = get_params(RADAR, candidate=candidate, alpha_long=alpha_long)
        self.assertEqual(bool(CP.safetyConfigs[-1].safetyParam & HyundaiSafetyFlags.ALKA_LONG) and candidate.config.flags & HyundaiFlags.CANFD == 0,
                         candidate in CUSTIN_RADAR_CARS and alpha_long, (candidate, alpha_long))

  def test_lkas_on(self):
    packer = CANPacker("hyundai_can_generated")
    for candidate, msgs, alpha_long, acc_enable, main_on, expected in (
      (CUSTIN, (RADAR,), True, 0, 0, True),
      (CUSTIN, (RADAR, ESCC), True, 0, 0, True),
      (ELANTRA[0], (RADAR,), True, 0, 0, True),
      (ELANTRA[1], (RADAR,), True, 0, 0, True),
      (CUSTIN, (RADAR,), True, 1, 1, False),   # ESC reports an SCC fault
      (CUSTIN, (RADAR,), False, 0, 0, False),  # stock longitudinal: ACC main, as before
      (CUSTIN, (RADAR,), False, 0, 1, True),
      (CAR.HYUNDAI_SONATA, (), True, 0, 0, False),  # any other car: unchanged
      (CAR.HYUNDAI_SONATA, (), False, 0, 1, True),
    ):
      with self.subTest(candidate=candidate, msgs=msgs, alpha_long=alpha_long, acc_enable=acc_enable, main_on=main_on):
        CI = CarInterface(get_params(*msgs, candidate=candidate, alpha_long=alpha_long))
        for i in range(1, 5):
          CI.update([(i * 10_000_000, [packer.make_can_msg("TCS13", 0, {"ACCEnable": acc_enable}),
                                       packer.make_can_msg("SCC11", 0, {"MainMode_ACC": main_on})])])
        self.assertEqual(CI.CS.lkas_on, expected)

  def main_presses(self, alka=True, alpha_long=True, candidate=CUSTIN, acc_enable=0, presses=3):
    """state at start, then after each press of the main button: (lkas_on, available, SCC11 main bit sent)"""
    packer = CANPacker("hyundai_can_generated")
    CP = get_params(RADAR, candidate=candidate, alpha_long=alpha_long)
    CP.alternativeExperience = ALTERNATIVE_EXPERIENCE.ALKA if alka else 0
    CI = CarInterface(CP)
    CC = car.CarControl.new_message().as_reader()
    out, t = [], 0
    for n in range(presses + 1):
      sent = None
      for main in ([1] * 30 if n else []) + [0] * 10:  # held for 0.3 s: one press is one toggle
        t += 10_000_000
        CS = CI.update([(t, [packer.make_can_msg("TCS13", 0, {"ACCEnable": acc_enable}),
                             packer.make_can_msg("SCC11", 0, {"MainMode_ACC": 1}),
                             packer.make_can_msg("CLU11", 0, {"CF_Clu_CruiseSwMain": main})])])
        for addr, dat, _ in CI.apply(CC, t)[1]:
          if addr == 0x420:
            sent = dat[0] & 1
      out.append((CI.CS.lkas_on, CS.cruiseState.available, sent))
    return out

  def test_main_button_is_the_switch(self):
    off, on = (False, False, 0), (True, True, 1)
    self.assertEqual(self.main_presses(), [off, on, off, on])
    # an SCC fault from the ESC wins, whatever the switch says
    self.assertEqual([s[:2] for s in self.main_presses(acc_enable=1)], [(False, False)] * 4)

  def test_main_button_unused_elsewhere(self):
    self.assertEqual([s[1:] for s in self.main_presses(alka=False)], [(True, 1)] * 4)
    self.assertEqual(self.main_presses(alpha_long=False), [(True, True, None)] * 4)
    self.assertEqual(self.main_presses(candidate=CAR.HYUNDAI_SONATA), [(False, True, 1)] * 4)


class TestCustinRadar(unittest.TestCase):
  def test_primary_target(self):
    can = Can(get_params(RADAR))
    # a guardrail beside us in another slot is decoded but never handed to radard
    rr = can.run(60, {PRIMARY: (40., 0.5, 15., 31), 0x23b: (30., 3.5, 0., 31)}, v_ego=20.)
    self.assertFalse(any(r.errors.canError for r in rr))
    self.assertFalse(any(r.points for r in rr[:CUSTIN_MIN_HITS - 1]))
    self.assertTrue(all(len(r.points) == 1 for r in rr[CUSTIN_MIN_HITS - 1:]))
    pt = rr[-1].points[0]
    self.assertAlmostEqual(pt.yRel, -0.5, delta=0.05)  # left is positive
    self.assertAlmostEqual(pt.vRel, -5., delta=0.1)
    self.assertEqual(len(can.RI.custin.all_points), 2)

  def test_beyond_102_m(self):
    # the top two bits used to be read as a flag: 104 m came out as 1.6 m
    for dist in (101., 104., 130., 210.):
      rr = Can(get_params(RADAR)).run(60, {PRIMARY: (dist, 0., 20., 31)})
      self.assertAlmostEqual(rr[-1].points[0].dRel, dist, delta=.2)

  def test_stopped_close_behind(self):
    rr = Can(get_params(RADAR)).run(60, {PRIMARY: (1.5, 0., 0., 31)}, v_ego=0.)
    self.assertAlmostEqual(rr[-1].points[0].dRel, 1.5, delta=0.1)

  def test_new_target_gets_a_new_track_id(self):
    can = Can(get_params(RADAR))
    first = can.run(60, {PRIMARY: (9., 0., 0., 31)}, v_ego=0.)[-1].points[0].trackId
    jump = can.run(9, {PRIMARY: (5.5, 0., 0., 31)}, v_ego=0.)[-1].points[0]
    self.assertNotEqual(jump.trackId, first)
    self.assertAlmostEqual(jump.dRel, 5.5, delta=0.1)

  def test_speed_above_102_kph(self):
    # V_ABS is 12 bits: read as 11 a car at 110 km/h came out as reversing towards us
    rr = Can(get_params(RADAR)).run(60, {PRIMARY: (50., 0., 110 / 3.6, 31)}, v_ego=110 / 3.6)
    self.assertAlmostEqual(rr[-1].points[0].vRel, 0., delta=0.1)

  def test_oncoming_car_is_no_lead(self):
    for candidate in CUSTIN_RADAR_CARS:
      with self.subTest(candidate=candidate):
        can = Can(get_params(RADAR, candidate=candidate))
        self.assertTrue(can.run(60, {PRIMARY: (30., 0., 0., 31)})[-1].points)  # stopped
        self.assertTrue(can.run(60, {PRIMARY: (30., 0., -0.3, 31)})[-1].points)  # noise around zero
        self.assertFalse(can.run(60, {PRIMARY: (30., 0., -7.5, 31)})[-1].points)
        self.assertTrue(can.run(60, {PRIMARY: (30., 0., 10., 31)})[-1].points)

  def test_silent_radar_reports_like_a_car_without_one(self):
    can = Can(get_params(RADAR))
    target = {PRIMARY: (40., 0., 20., 31)}
    self.assertTrue(can.run(60, target)[-1].points)
    rr = can.run(200)  # e.g. disabled together with the ECU
    self.assertFalse(any(r.points or r.errors.canError for r in rr))
    self.assertGreaterEqual(len(rr), 33)  # ~20 Hz once SILENT_UPDATES have passed
    rr = can.run(60, target)  # a radar that comes back has to settle again
    self.assertFalse(any(r.errors.canError for r in rr))
    self.assertFalse(any(r.points for r in rr[:CUSTIN_MIN_HITS - 1]))
    self.assertTrue(rr[-1].points)

  def test_partial_first_frame_is_no_can_error(self):
    can = Can(get_params(RADAR))
    target = {PRIMARY: (40., 0., 20., 31)}
    first = can.step(target, addrs=CUSTIN_RADAR_ADDRS[5:])
    self.assertFalse(first.errors.canError or first.points)
    self.assertTrue(can.run(60, target)[-1].points)

  def test_lost_target_message_is_a_can_error(self):
    can = Can(get_params(RADAR))
    target = {PRIMARY: (40., 0., 20., 31)}
    can.run(60, target)
    self.assertTrue(can.run(100, target, addrs=CUSTIN_RADAR_ADDRS[1:])[-1].errors.canError)

  def test_with_escc(self):
    for alpha_long in (False, True):
      with self.subTest(alpha_long=alpha_long):
        # both messages: the car's own radar, 0x2AB's lead is not used
        rr = Can(get_params(ESCC, RADAR, alpha_long=alpha_long)).run(60, {PRIMARY: (40., 0., 20., 31)}, escc=70.)
        self.assertAlmostEqual(rr[-1].points[0].dRel, 40., delta=0.2)
        # only 0x2AB: its single lead, exactly as before
        rr = Can(get_params(ESCC, alpha_long=alpha_long)).run(60, escc=70.)
        self.assertAlmostEqual(rr[-1].points[0].dRel, 70., delta=0.2)


class TestReverseLkas11(unittest.TestCase):
  """some Elantra cameras stop sending LKAS11 in reverse"""
  GEARS = {"D": 5, "N": 6, "R": 7}

  def run_gear(self, CI, gear, n, lkas11=True):
    valid = []
    for _ in range(n):
      self.i += 1
      hybrid = bool(CI.CP.flags & HyundaiFlags.HYBRID)
      frames = [self.packer.make_can_msg(*(("ELECT_GEAR", 0, {"Elect_Gear_Shifter": self.GEARS[gear]}) if hybrid else
                                           ("LVR12", 0, {"CF_Lvr_Gear": self.GEARS[gear]})))]
      if lkas11:
        frames.append(self.packer.make_can_msg("LKAS11", 2, {"CF_Lkas_MsgCount": self.i % 16}))
      CI.update([(self.i * 10_000_000, frames)])
      valid.append(CI.can_parsers[Bus.cam].can_valid)
    return valid

  def setUp(self):
    self.packer = CANPacker("hyundai_can_generated")
    self.i = 0

  def test_missing_in_reverse_only(self):
    for candidate in CUSTIN_RADAR_CARS:
      with self.subTest(candidate=candidate):
        CI = CarInterface(get_params(RADAR, candidate=candidate))
        self.run_gear(CI, "D", 200)
        self.assertTrue(all(self.run_gear(CI, "R", 4000, lkas11=False)))
        self.assertTrue(all(self.run_gear(CI, "N", 20, lkas11=False)))  # the camera needs a moment to come back
        self.assertTrue(all(self.run_gear(CI, "D", 200)))
        self.assertFalse(self.run_gear(CI, "D", 100, lkas11=False)[-1])  # unplugged while driving is still an error

  def test_still_missing_after_reverse(self):
    CI = CarInterface(get_params(RADAR, candidate=ELANTRA[0]))
    self.run_gear(CI, "D", 200)
    self.run_gear(CI, "R", 200, lkas11=False)
    self.assertFalse(self.run_gear(CI, "D", 100, lkas11=False)[-1])

  def test_other_cars_unchanged(self):
    CI = CarInterface(get_params(candidate=CAR.HYUNDAI_SONATA))
    self.run_gear(CI, "D", 200)
    self.assertFalse(self.run_gear(CI, "R", 100, lkas11=False)[-1])


if __name__ == "__main__":
  unittest.main()
