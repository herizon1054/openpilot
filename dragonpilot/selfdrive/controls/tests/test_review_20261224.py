"""2026-12-24 橫向／縱向檢查修正的回歸測試：DTSC 彎中煞車、DTSC 出彎時間、HTD 停車、煞停蠕行、ACM 下坡。"""
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from opendbc.car.structs import car
from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.modeld.constants import ModelConstants
from dragonpilot.selfdrive.controls.lib import lat_htd
from dragonpilot.selfdrive.controls.lib.lon_acm import ACM
from dragonpilot.selfdrive.controls.lib import lon_dtsc
from dragonpilot.selfdrive.controls.lib.lon_dtsc import DTSC


class _Params:
  def get_bool(self, _):
    return True

  def get(self, _):
    return 60


def _curve_model(v, curvature):
  t = np.array(ModelConstants.T_IDXS)
  n = len(t)
  return NS(position=NS(x=list(v * t), y=[0.0] * n), velocity=NS(x=[v] * n), orientationRate=NS(z=[curvature * v] * n))


class TestReview20261224(OpenpilotTestCase):
  def _dtsc(self):
    with patch('dragonpilot.selfdrive.controls.lib.lon_dtsc.Params', _Params):
      return DTSC()

  def test_dtsc_brakes_when_already_in_curve(self):
    d = self._dtsc()
    for _ in range(40):
      _, a_max = d.get_mpc_constraints(_curve_model(20.0, 1 / 80), 20.0, -3.5, 2.0)
    near = np.array(T_IDXS_MPC) <= 0.9
    assert near.sum() > 1
    assert np.all(a_max[near] < -1.0)   # 不能只有第 0 點

  def test_dtsc_releases_soon_after_curve(self):
    d = self._dtsc()
    for _ in range(40):
      d.get_mpc_constraints(_curve_model(20.0, 1 / 80), 20.0, -3.5, 2.0)
    n = 0
    while d.active and n < 2000:
      d.get_mpc_constraints(_curve_model(12.0, 0.0), 12.0, -3.5, 2.0)
      n += 1
    assert n * 0.05 < 20.0

  def test_htd_keeps_state_through_a_stop(self):
    now = [100.0]
    clock = NS(monotonic=lambda: now[0], time=lambda: now[0])
    with patch.object(lat_htd, 'Params', _Params), patch.object(lat_htd, 'time', clock), patch.object(lat_htd, '_log', lambda _: None):
      h = lat_htd.HumanTurnDetection()

      def step(n, angle, torque, v, pressed):
        for _ in range(n):
          now[0] += 0.01
          allowed, state = h.update(True, False, angle, torque, v, pressed)
        return allowed, state

      assert step(50, 200., 300., 3.0, True) == (False, lat_htd.HTDState.MANUAL_TURN)
      assert not step(200, 200., 20., 0.0, False)[0]    # 轉到一半停車
      assert not step(5, 200., 20., 0.5, False)[0]      # 再起步，方向盤還在 200 度
      assert step(150, 5., 0., 2.0, False)[0]           # 回正後恢復

  def test_htd_does_not_trigger_at_standstill(self):
    with patch.object(lat_htd, 'Params', _Params), patch.object(lat_htd, '_log', lambda _: None):
      h = lat_htd.HumanTurnDetection()
      for _ in range(50):
        assert h.update(True, False, 200., 300., 0.0, True)[0]

  def test_soft_stop_deepens_when_creeping(self):
    CP = car.CarParams.new_message(brand="toyota", stopAccel=-2.0)
    CP.longitudinalTuning.kiBP = [0.]
    CP.longitudinalTuning.kiV = [0.]
    lc = LongControl(CP)
    CS = NS(vEgo=0.15, aEgo=0.0, brakePressed=False, standstill=False, cruiseState=NS(standstill=False))
    out = [float(lc.update(True, CS, 0.0, True, (-3.5, 2.0))) for _ in range(500)]
    assert np.allclose(out[5:140], -0.20)      # 前 1.5 s 與原本相同
    assert np.isclose(out[-1], -2.0)           # 之後加深到 stopAccel
    assert min(out) >= -2.0

  def test_acm_never_accelerates_when_overspeed_downhill(self):
    a = ACM()
    for grade, expect_max in ((0.0, -0.29), (0.10, 0.0)):
      a.update_states(NS(orientationNED=[0., -np.arctan(grade), 0.]), NS(leadOne=NS(present=False)), False, 20.0, 16.0)
      assert a.active
      assert a.coast(-0.5) <= expect_max

  def test_ltd_does_not_replace_running_lane_change(self):
    with patch('dragonpilot.selfdrive.controls.lib.lat_ltd.Params', lambda: NS(get_bool=lambda _: True, get=lambda _: 30)):
      dh = DesireHelper(dp_lat_lca_speed=20)

    def step(v, blinker, pressed=False, probs=0.9):
      cs = NS(vEgo=v, leftBlinker=blinker, rightBlinker=False, leftBlindspot=False, rightBlindspot=False,
              steeringPressed=pressed, steeringTorque=200. if pressed else 0.)
      dh.update(cs, True, 0.9 if dh.lane_change_state == log.LaneChangeState.laneChangeStarting else 0.0, False, False, [probs] * 4)
      return dh.desire

    step(10., False)
    step(10., True)
    assert step(10., True, pressed=True) == log.Desire.none or dh.lane_change_state == log.LaneChangeState.laneChangeStarting
    assert step(7., True, probs=0.3) == log.Desire.laneChangeLeft   # 變道中減速、車道線變弱

  def test_dtsc_brakes_inside_wide_curve(self):
    d = self._dtsc()     # R=200 m、90 km/h：原本 R>100 m 人在彎中不煞
    for _ in range(40):
      _, a_max = d.get_mpc_constraints(_curve_model(25.0, 1 / 200), 25.0, -3.5, 2.0)
    assert np.all(a_max[np.array(T_IDXS_MPC) <= 0.9] < -0.8)

  def test_dtsc_far_curve_brakes_gently_and_never_accelerates_into_it(self):
    d = self._dtsc()
    t = np.array(ModelConstants.T_IDXS)
    v = 60 / 3.6
    m = _curve_model(v, 0.0)
    m.orientationRate.z = list(np.interp(v * t, [120., 150.], [0., 1 / 80]) * v)
    for _ in range(60):
      _, a_max = d.get_mpc_constraints(m, v, -3.5, 2.0)
    assert -1.3 < a_max[1] < -0.2       # 最初版約 -1.5；v5 刻意提早減速，約 -1.14
    # 快減到彎速（比彎速快 1 m/s，彎速依 LAT_LIMIT_V 計算，調參數不用改測試），彎還在前方
    slow = 1.0 + 0.95 * np.sqrt(np.interp(12.0, lon_dtsc.LAT_LIMIT_BP, lon_dtsc.LAT_LIMIT_V) * 80)
    m = _curve_model(slow, 0.0)
    m.orientationRate.z = list(np.interp(slow * t, [40., 60.], [0., 1 / 80]) * slow)
    for _ in range(40):
      _, a_max = d.get_mpc_constraints(m, slow, -3.5, 2.0)
    assert np.max(a_max) < 0.3          # 原本 2.0

  def test_dtsc_limits_accel_toward_curve_when_not_active(self):
    d = self._dtsc()     # 04 段實車：急彎前車速略低於彎速，DTSC 沒啟動，卻被要求 +0.97
    limit = 0.95 * np.sqrt(np.interp(9.0, lon_dtsc.LAT_LIMIT_BP, lon_dtsc.LAT_LIMIT_V) * 40)
    v = limit - 0.5
    t = np.array(ModelConstants.T_IDXS)
    m = _curve_model(v, 0.0)
    m.orientationRate.z = list(np.interp(v * t, [30., 45.], [0., 1 / 40]) * v)
    for _ in range(40):
      _, a_max = d.get_mpc_constraints(m, v, -3.5, 2.0)
    assert not d.active
    assert np.max(a_max) < 0.4          # v5 是 2.0
    m = _curve_model(v, 0.0)            # 直線不限制
    for _ in range(40):
      _, a_max = d.get_mpc_constraints(m, v, -3.5, 2.0)
    assert np.all(a_max == 2.0)
