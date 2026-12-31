"""dp - traffic stop: 真 acados MPC（第三欄靜止障礙物）的整合測試。

需要已編好的 long_mpc solver（裝置上或 scons 建置後）。閉迴路：plannerd 頻率跑 TrafficStop + MPC，
車輛端 100 Hz 積分；車輛只跟 MPC 候選（等於 e2e 沒介入、LBM ratio=0 的最壞情況）。
數字基準來自 2026-12-22 在 x86 上用 comma-deps-acados 0.2.2 跑出的結果（規劃文件 11.2）。
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, T_IDXS, LongitudinalPlanSource
from openpilot.selfdrive.modeld.constants import ModelConstants
from dragonpilot.selfdrive.controls.lib import lon_traffic_stop as lts

CTRL_T = ModelConstants.T_IDXS[:CONTROL_N]
MDL_T = ModelConstants.T_IDXS
NO_LEAD = NS(present=False, dRel=0.0, vLead=0.0, aLeadK=0.0, aLeadTau=1.5, modelProb=0.0)
RADAR = NS(leadOne=NO_LEAD, leadTwo=NO_LEAD)
CS = NS(gasPressed=False, steeringAngleDeg=0.0, leftBlinker=False)


def red_model(remaining, v_ego):
  xs = [min(remaining, v_ego * t) for t in MDL_T]
  vs = [v_ego if v_ego * t < remaining else 0.0 for t in MDL_T]
  xs[-1] = xs[-2] = max(remaining, 0.0)
  vs[-1] = 0.0
  n = len(MDL_T)
  return NS(position=NS(x=xs, y=[0.0] * n, z=[0.0] * n), velocity=NS(x=vs), big=False, frameDropPerc=0.0)


def run(v0_kph, line=200.0, dt=0.05, seconds=60.0, action_t=0.2):
  mpc, ts = LongitudinalMpc(dt=0.05), lts.TrafficStop()
  v0 = v0_kph / 3.6
  v, a, pos, mono = v0, 0.0, 0.0, 0
  a_min, stopped_at, sources = 0.0, None, set()
  for _ in range(int(seconds / dt)):
    ts.update(enabled=True, model=red_model(line - pos, v), car_state=CS, lead_one=NO_LEAD,
              v_ego=v, a_ego=a, v_cruise=v0, mono_time=mono)
    mpc.set_weights(prev_accel_constraint=v > 0.1)
    mpc.set_cur_state(v, a)
    mpc.update(None, RADAR, stop_obstacle_m=ts.obstacle_m)
    assert mpc.solution_status == 0
    sources.add(mpc.source)
    vt = np.interp(CTRL_T, T_IDXS, mpc.v_solution)
    at = np.interp(CTRL_T, T_IDXS, mpc.a_solution)
    a = float(np.clip(min(get_accel_from_plan(vt, at, CTRL_T, action_t=action_t), max(-0.5, min(2.0, v0 - v))), -3.5, 2.0))
    if v < 0.3 and a < 0.1:
      v, a = 0.0, 0.0
      stopped_at = pos if stopped_at is None else stopped_at
    a_min = min(a_min, a)
    for _ in range(int(round(dt / 0.01))):
      v = max(0.0, v + a * 0.01)
      pos += v * 0.01
      if v < 0.3 and a < 0.1 and ts.obstacle_m is not None:
        v = 0.0
        stopped_at = pos if stopped_at is None else stopped_at
    mono += int(dt * 1e9)
  return dict(a_min=a_min, gap=line - (stopped_at if stopped_at is not None else pos), state=ts.state, sources=sources)


@pytest.mark.parametrize("kph, max_decel", [(30, 1.8), (40, 1.8), (50, 1.9), (60, 2.3)])
def test_stops_before_model_line_with_comfortable_decel(kph, max_decel):
  r = run(kph)
  assert r['state'] == lts.STOPPED
  assert 2.0 <= r['gap'] <= 7.0            # D25：補回 MPC 自己留的距離（舊版 6.0～9.5）
  assert r['a_min'] >= -max_decel
  assert LongitudinalPlanSource.lead2 in r['sources']


@pytest.mark.parametrize("kph", [40, 50])
def test_low_model_rate_still_stops(kph):
  r = run(kph, dt=0.1)          # 大模型掉幀到 10 Hz
  assert r['state'] == lts.STOPPED
  assert 2.0 <= r['gap'] <= 8.0
  assert r['a_min'] >= -2.3


def test_disabled_column_is_identical_to_no_column():
  a, b = LongitudinalMpc(dt=0.05), LongitudinalMpc(dt=0.05)
  for mpc, obs in ((a, None), (b, 1e5)):
    mpc.set_weights()
    mpc.set_cur_state(20.0, 0.0)
    mpc.update(None, RADAR, stop_obstacle_m=obs)
  np.testing.assert_allclose(a.a_solution, b.a_solution, atol=1e-3)  # 1e5 遠大於假前車障礙物，min() 結果相同
  assert a.source != LongitudinalPlanSource.lead2
