"""加速個性化 + ACM（Candy0707 Candy-OSM 移植）。"""
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from dragonpilot.selfdrive.controls.lib import lon_accel_personality as lap
from dragonpilot.selfdrive.controls.lib.lon_accel_personality import (
  ACM_MAX_JERK, ACM_MIN_ACCEL, A_MAX_BP, A_MAX_V, COAST_DRAG_BP, COAST_DRAG_V, AccelPersonality, AccelPersonalityController)
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_planner import get_cruise_accel

DT = 0.05
NO_LEAD = NS(present=False, dRel=0.0, vRel=0.0, vLead=0.0)


def _controller(personality=1, enabled=True):
  params = NS(get=lambda _, **kw: personality, get_bool=lambda _: enabled)
  mpc = NS(dt=DT, source=LongitudinalPlanSource.lead0, params=np.full((13, 6), 1.45))
  with patch.object(lap, 'Params', lambda: params):
    return AccelPersonalityController(NS(longitudinalActuatorDelay=0.15), mpc)


def _lead(d_rel, v_ego, v_lead):
  return NS(present=True, dRel=d_rel, vRel=v_lead - v_ego, vLead=v_lead)


class TestAccelPersonality(OpenpilotTestCase):
  def _settle(self, personality, v, v_cruise):
    c = _controller(personality)
    for _ in range(400):
      c.update_target(None, v, 0.0, v_cruise)
    return c.get_accel_limits(v)

  def test_limits_settle_on_table(self):
    for personality in AccelPersonality:
      for v, a_max in zip(A_MAX_BP, A_MAX_V[personality], strict=True):
        assert np.isclose(self._settle(personality, v, v + 10.0)[1], a_max)

  def test_overspeed_coasts(self):
    for personality in AccelPersonality:
      a_min, a_max = self._settle(personality, 25.0, 15.0)
      assert np.isclose(a_min, np.interp(25.0, COAST_DRAG_BP, COAST_DRAG_V[personality])) and np.isclose(a_max, 0.0)

  def test_enabled_flag(self):
    assert _controller(enabled=True).is_enabled() and not _controller(enabled=False).is_enabled()

  def test_cruise_recovers_from_output_only_when_enabled(self):
    args = (30.0, 20.0, 1.0, -1.0, DT, -0.1, 1.5)   # 前一幀 a_cruise = 1.0，實際輸出 = -1.0（前車煞車中）
    step = 0.93333 * DT                             # 20 m/s 的巡航 jerk
    assert np.isclose(get_cruise_accel(*args), 1.0 + step, atol=1e-4)
    assert np.isclose(get_cruise_accel(*args, jerk_up_from_target=True), -1.0 + step, atol=1e-4)

  def test_release_faster_only_up_to_zero(self):
    kw = dict(jerk_up_from_target=True, release_jerk=4.0)
    step = 0.93333 * DT
    # 還在煞車：照 release_jerk 放
    assert np.isclose(get_cruise_accel(30.0, 20.0, 1.0, -1.0, DT, -0.1, 1.5, **kw), -1.0 + 4.0 * DT, atol=1e-4)
    # 快到 0：最多加快到 0，0 以上照 Candy 的斜率
    assert np.isclose(get_cruise_accel(30.0, 20.0, 1.0, -0.1, DT, -0.1, 1.5, **kw), 0.0, atol=1e-4)
    assert np.isclose(get_cruise_accel(30.0, 20.0, 0.2, 0.2, DT, -0.1, 1.5, **kw), 0.2 + step, atol=1e-4)
    # 超速時的巡航目標仍然有效，不會因為放煞車而加速
    assert get_cruise_accel(10.0, 20.0, -1.0, -1.0, DT, -0.1, 1.5, **kw) <= -0.1


class TestACM(OpenpilotTestCase):
  def _run(self, c, lead, a_mpc=0.3, source=LongitudinalPlanSource.lead0, two=NO_LEAD, n=60):
    c.mpc.source = source
    for _ in range(n):
      c.acm.update_target({'radarState': NS(leadOne=lead, leadTwo=two)}, 0.0, 0.0, 0.0)
      out = c.acm.get_acm_ctrl_acc(a_mpc)
    return out

  def test_slows_for_slower_lead(self):
    v, vl = 80 / 3.6, 50 / 3.6
    expect = -(v - vl) ** 2 / (2 * (90 - 6 - 1.45 * vl))
    assert np.isclose(self._run(_controller(), _lead(90., v, vl)), expect, atol=1e-3)

  def test_limited_and_jerk_limited(self):
    c = _controller()
    self._run(c, NO_LEAD, n=1)
    outs = [self._run(c, _lead(80., 25., 0.), n=1) for _ in range(60)]
    assert np.isclose(min(outs), ACM_MIN_ACCEL)
    assert np.all(np.diff([0.3] + outs) >= -ACM_MAX_JERK * DT - 1e-9)

  def test_inactive_returns_mpc(self):
    assert self._run(_controller(), NO_LEAD) == 0.3
    assert self._run(_controller(), _lead(80., 20., 22.)) == 0.3       # 前車較快
    assert self._run(_controller(), _lead(20., 20., 18.)) == 0.3       # 已在跟車距離內

  def test_traffic_stop_line_is_not_a_lead(self):
    two = _lead(60., 20., 5.)
    assert self._run(_controller(), NO_LEAD, source=LongitudinalPlanSource.lead1, two=two) < 0
    # lead2 = 紅綠燈虛擬停止線，不能拿 leadTwo 來算
    assert self._run(_controller(), NO_LEAD, source=LongitudinalPlanSource.lead2, two=two) == 0.3
