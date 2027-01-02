import random
import unittest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.hyundai.carcontroller import DRIVER_HANDOVER_FRAMES
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, HyundaiSafetyFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.common import CANPackerSafety
from opendbc.safety.tests.libsafety import libsafety_py

CUSTIN = CAR.HYUNDAI_CUSTIN_1ST_GEN


def get_params(car, alpha_long=True):
  return CarInterface.get_params(car, gen_empty_fingerprint(), [], alpha_long=alpha_long, is_release=False, docs=False)


class Car:
  """The real CarController, its LKAS11 checked by the real safety code"""
  def __init__(self, car=CUSTIN):
    self.CP = get_params(car)
    self.CI = CarInterface(self.CP)
    self.CI.update([])
    self.packer = CANPackerSafety("hyundai_can_generated")
    self.safety = libsafety_py.libsafety
    self.safety.set_safety_hooks(CarParams.SafetyModel.hyundai, self.CP.safetyConfigs[0].safetyParam)
    self.safety.init_tests()
    self.safety.set_controls_allowed(True)
    self.t = 0

  def step(self, torque, driver=0, v_ego=10.):
    self.t += 10000
    self.safety.set_timer(self.t)
    self.safety.safety_rx_hook(self.packer.make_can_msg_safety("MDPS12", 0, {"CR_Mdps_StrColTq": driver}))
    self.CI.CS.out.vEgo = v_ego
    self.CI.CS.out.steeringTorque = driver
    CC = structs.CarControl()
    CC.enabled = CC.latActive = True
    CC.actuators.torque = torque
    out, msgs = self.CI.CC.update(CC.as_reader(), self.CI.CS, self.t * 1000)
    lkas = next(m for m in msgs if m[0] == 0x340)
    sent = self.safety.safety_tx_hook(libsafety_py.make_CANPacket(lkas[0], lkas[2], lkas[1]))
    return out.torqueOutputCan, sent


class TestCustinSteer(unittest.TestCase):
  def test_safety_param_custin_only(self):
    for alpha_long in (False, True):
      for car in CAR:
        param = get_params(car, alpha_long).safetyConfigs[-1].safetyParam
        self.assertEqual(bool(param & HyundaiSafetyFlags.CUSTIN_STEER), car == CUSTIN, car)

  def test_ramp_by_speed(self):
    for kph, rate in ((10, 4), (40, 4), (50, 3), (110, 3)):
      c = Car()
      applied = [c.step(1., v_ego=kph / 3.6) for _ in range(150)]
      self.assertTrue(all(sent for _, sent in applied))
      self.assertEqual(applied[1][0] - applied[0][0], rate)
      self.assertEqual(applied[-1][0], 409)

  def test_resting_hand_keeps_half(self):
    c = Car()
    for _ in range(150):
      torque, sent = c.step(1., driver=-186)
      self.assertTrue(sent)
    self.assertEqual(torque, 409 - (186 - 88) * 2)

  def test_driver_against(self):
    for driver, expected in ((-40, 409), (-60, 384), (-293, 0)):  # the wheel's own inertia, a light hand, a push
      c = Car()
      for _ in range(150):
        torque, sent = c.step(1., driver=driver)
        self.assertTrue(sent)
      self.assertEqual(torque, expected)

  def test_handover(self):
    for driver in (-310, 310):
      c = Car()
      for _ in range(150):
        c.step(1.)
      for _ in range(60):
        torque, sent = c.step(1., driver=driver)
        self.assertTrue(sent)
      self.assertEqual(torque, 0)
      for _ in range(DRIVER_HANDOVER_FRAMES - 1):
        self.assertEqual(c.step(1.)[0], 0)
      self.assertGreater([c.step(1.)[0] for _ in range(5)][-1], 0)

  def test_sum_with_driver(self):
    c = Car()
    for _ in range(150):
      torque, _ = c.step(1., driver=280)
    self.assertEqual(torque, 584 - 280)

  def test_never_blocked_by_safety(self):
    rng = random.Random(0)
    c = Car()
    torque, driver, v = 0., 0., 10.
    for i in range(60000):
      if i % 20 == 0:
        torque = rng.choice((-1., 1., rng.uniform(-1, 1), 0.))
      driver = max(-400., min(400., driver + rng.uniform(-8, 8)))
      v = max(0., min(35., v + rng.uniform(-.1, .1)))
      applied, sent = c.step(torque, int(driver), v)
      self.assertTrue(sent, (i, applied, driver))

  def test_other_cars_unchanged(self):
    c = Car(CAR.HYUNDAI_ELANTRA_2021)
    applied = [c.step(1., driver=0) for _ in range(150)]
    self.assertEqual(applied[1][0] - applied[0][0], 3)
    for _ in range(150):
      torque, sent = c.step(1., driver=-186)
      self.assertTrue(sent)
    self.assertEqual(torque, 384 - (186 - 50) * 2)


if __name__ == "__main__":
  unittest.main()
