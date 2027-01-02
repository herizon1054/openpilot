from types import SimpleNamespace

from opendbc.car import gen_empty_fingerprint
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR
from opendbc.car.structs import car
from opendbc.car.vehicle_model import VehicleModel
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.latcontrol_torque_custin import LatControlTorqueCustin
from openpilot.selfdrive.locationd.lagd import LateralLagEstimator, MAX_LAG, MIN_VEGO


def get_params(c):
  return CarInterface.get_params(c, gen_empty_fingerprint(), [], alpha_long=True, is_release=False, docs=False)


class TestLatControlTorqueCustin(OpenpilotTestCase):
  def run_controller(self, curvature, v_ego=12., plan=None):
    CP = get_params(CAR.HYUNDAI_CUSTIN_1ST_GEN)
    LaC, VM = LatControlTorqueCustin(CP.as_reader(), CarInterface(CP), DT_CTRL), VehicleModel(CP)
    assert LaC.nn_v2 and LaC.steer_max == 1.0
    LaC.plan = plan
    CS = car.CarState.new_message(vEgo=v_ego)
    params = log.VehicleParameters.new_message()
    for _ in range(200):
      torque, _, lac_log = LaC.update(True, CS, VM, params, False, curvature, False, 0.53)
    return torque, lac_log

  def test_turns_the_requested_way(self):
    for v_ego in (4., 12., 30.):
      k = min(0.05, 2. / v_ego ** 2)
      left, _ = self.run_controller(k, v_ego)
      right, _ = self.run_controller(-k, v_ego)
      assert left * right < 0
      assert -1. <= left <= 1. and -1. <= right <= 1.
      # same sign as the stock controller: positive request, negative output
      assert left < 0

  def test_bad_plan_falls_back(self):
    empty = SimpleNamespace(orientationRate=SimpleNamespace(z=[]), velocity=SimpleNamespace(x=[]))
    assert self.run_controller(0.01, plan=empty)[0] == self.run_controller(0.01, plan=None)[0]

  def test_lag_range_custin_only(self):
    custin = LateralLagEstimator(get_params(CAR.HYUNDAI_CUSTIN_1ST_GEN), 0.05)
    other = LateralLagEstimator(get_params(CAR.HYUNDAI_ELANTRA_2021), 0.05)
    assert (custin.max_lag, custin.min_vego) == (1.0, 15.0)
    assert (other.max_lag, other.min_vego) == (MAX_LAG, MIN_VEGO)
