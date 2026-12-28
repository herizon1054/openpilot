import unittest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda.eps_mod import EPS_MOD_LOOKUP, EPS_MOD_PID, eps_mod_torque, get_eps_mod_lookup
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, HondaFlags

STOCK_FW = b"39990-TBA-A030\x00\x00"
MODIFIED_FW = b"39990-TBA,A030\x00\x00"


def get_params(candidate, eps_fw):
  car_fw = [structs.CarParams.CarFw(ecu="eps", fwVersion=eps_fw, address=0x18da30f1)]
  return CarInterface.get_params(candidate, gen_empty_fingerprint(), car_fw, False, False, docs=False)


class TestEpsMod(unittest.TestCase):
  def test_flag_does_not_collide(self):
    others = [f for f in HondaFlags if f is not HondaFlags.EPS_MODIFIED]
    assert not any(f & HondaFlags.EPS_MODIFIED for f in others)

  def test_stock_eps_is_upstream(self):
    for candidate in (CAR.HONDA_CIVIC, CAR.HONDA_ACCORD, CAR.HONDA_CRV_5G):
      CP = get_params(candidate, STOCK_FW)
      assert not CP.flags & HondaFlags.EPS_MODIFIED
      assert not CP.dashcamOnly
      assert get_eps_mod_lookup(CP) is None
    self.assertAlmostEqual(get_params(CAR.HONDA_CIVIC, STOCK_FW).lateralTuning.pid.kpV[0], 1.1, places=5)

  def test_modified_eps_is_not_dashcam(self):
    for candidate in (CAR.HONDA_CIVIC, CAR.HONDA_ACCORD, CAR.HONDA_CRV_5G, CAR.HONDA_PILOT):
      CP = get_params(candidate, MODIFIED_FW)
      assert CP.flags & HondaFlags.EPS_MODIFIED
      assert not CP.dashcamOnly

  def test_modified_eps_gains(self):
    for candidate, (kp, ki) in EPS_MOD_PID.items():
      pid = get_params(candidate, MODIFIED_FW).lateralTuning.pid
      self.assertAlmostEqual(pid.kpV[0], kp[0], places=5)
      self.assertAlmostEqual(pid.kiV[0], ki[0], places=5)

  def test_lookup_only_where_the_curve_changes(self):
    assert get_eps_mod_lookup(get_params(CAR.HONDA_CIVIC, MODIFIED_FW)) == EPS_MOD_LOOKUP[CAR.HONDA_CIVIC]
    # gains only, or no tune at all: the stock STEER_MAX scaling stays in charge
    assert get_eps_mod_lookup(get_params(CAR.HONDA_ACCORD, MODIFIED_FW)) is None
    assert get_eps_mod_lookup(get_params(CAR.HONDA_PILOT, MODIFIED_FW)) is None

  def test_curve(self):
    for lookup in EPS_MOD_LOOKUP.values():
      bp, v = lookup
      assert eps_mod_torque(lookup, 0.0) == 0
      assert eps_mod_torque(lookup, 1.0) == v[-1] == 3840
      assert eps_mod_torque(lookup, -1.0) == -3840
      # saturates instead of extrapolating
      assert eps_mod_torque(lookup, 1.5) == 3840
      assert eps_mod_torque(lookup, -1.5) == -3840
      # the stock part of the map is untouched: 2560 in, 2560 out
      knee = bp[1] / bp[-1]
      assert eps_mod_torque(lookup, knee) == 2560
      assert eps_mod_torque(lookup, -knee) == -2560
      # monotonic, and above the knee it asks for more than the stock limit
      samples = [eps_mod_torque(lookup, t / 100) for t in range(-100, 101)]
      assert samples == sorted(samples)
      assert eps_mod_torque(lookup, (knee + 1) / 2) > 2560


if __name__ == "__main__":
  unittest.main()
