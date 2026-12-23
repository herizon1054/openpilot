"""lon_traffic_stop 原型的閉迴路測試（純 python，不需 acados）。

車輛模型是簡化的「MPC 代理」：有障礙物時以停在 obstacle - STOP_DISTANCE 所需的減速度煞車
（上限 3.5），沒有障礙物時維持車速。只驗證狀態機與距離推算，不代表真實 MPC 曲線。
"""
import sys
from pathlib import Path
from itertools import pairwise
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lon_traffic_stop as lts  # noqa: E402

N = 33
T = [10.0 * (i / (N - 1)) ** 2 for i in range(N)]


def make_model(remaining, v_ego, red=True, big=False, frame_drop=0.0, grade=0.0):
  if red:
    # 模型規劃在 remaining 處停下
    xs = [min(remaining, v_ego * t) for t in T]
    vs = [v_ego if v_ego * t < remaining else 0.0 for t in T]
    xs[-1] = xs[-2] = max(remaining, 0.0)
    vs[-1] = 0.0
  else:
    xs = [max(v_ego, 10.0) * t for t in T]
    vs = [max(v_ego, 10.0)] * N
  zs = [grade * x for x in xs]
  return NS(position=NS(x=xs, y=[0.0] * N, z=zs), velocity=NS(x=vs), big=big, frameDropPerc=frame_drop * 100)


def cs(gas=False, steer=0.0, left=False):
  return NS(gasPressed=gas, steeringAngleDeg=steer, leftBlinker=left)


NO_LEAD = NS(present=False, dRel=0.0)


def run(ts, v0, line, steps, *, dt=0.05, red_fn=lambda i, pos, v: True, big_fn=lambda i: False,
        drop_fn=lambda i: 0.0, adj=0.0):
  v, pos, mono = v0, 0.0, 0
  hist = []
  for i in range(steps):
    m = make_model(line - pos, v, red=red_fn(i, pos, v), big=big_fn(i), frame_drop=drop_fn(i))
    ts.update(enabled=True, model=m, car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0,
              v_cruise=v0, distance_adjust_m=adj, mono_time=mono)
    a = 0.0
    if ts.obstacle_m is not None:
      room = ts.obstacle_m - lts.MPC_STOP_DISTANCE
      a = -min(3.5, v * v / (2 * max(room, 0.3))) if v > 0 else 0.0
    v = max(0.0, v + a * dt)
    if ts.obstacle_m is not None and v < lts.STOPPED_SPEED_MS:
      v = 0.0   # longcontrol stopping 狀態（shouldStop）直接停住
    pos += v * dt
    mono += int(dt * 1e9)
    hist.append((ts.state, v, pos, ts.obstacle_m, ts.reason))
  return hist


def test_approach_enters_latches_and_stops_before_line():
  ts = lts.TrafficStop()
  hist = run(ts, 50 / 3.6, 120.0, 600)
  states = [h[0] for h in hist]
  assert lts.STOPPING in states and states[-1] == lts.STOPPED
  # 先進 STOPPING、之後才鎖存給障礙物（閘門）
  first_stopping = states.index(lts.STOPPING)
  first_obs = next(i for i, h in enumerate(hist) if h[3] is not None)
  assert first_obs > first_stopping
  final_pos = hist[-1][2]
  # A/B 幾何：停在模型停止點前約 1.5 + 6 m
  assert 120.0 - final_pos == pytest.approx(7.5, abs=1.5)


def test_time_base_independent_of_model_rate():
  # D1：20 Hz 與 10 Hz（大模型掉幀）停車位置應一致
  a = run(lts.TrafficStop(), 50 / 3.6, 120.0, 600, dt=0.05)[-1][2]
  b = run(lts.TrafficStop(), 50 / 3.6, 120.0, 300, dt=0.10)[-1][2]
  assert a == pytest.approx(b, abs=1.0)


def test_entry_too_late_is_declined():
  ts = lts.TrafficStop()
  hist = run(ts, 60 / 3.6, 20.0, 3)
  assert all(h[0] == lts.CRUISE for h in hist)
  assert hist[-1][4] == "entry_too_late"


def test_stop_hold_ignores_green_below_3mps():
  ts = lts.TrafficStop()
  # 前段紅燈；車速 < 3 m/s 且仍在 STOPPING 時改成綠燈幀 -> 不取消
  hist = run(ts, 30 / 3.6, 60.0, 600,
             red_fn=lambda i, pos, v: not (0.2 < v < 2.9))
  assert hist[-1][0] == lts.STOPPED


def test_green_releases_after_stopped_grace():
  ts = lts.TrafficStop()
  hist = run(ts, 30 / 3.6, 60.0, 400)
  assert hist[-1][0] == lts.STOPPED
  for _ in range(5):
    ts.update(enabled=True, model=make_model(50.0, 0.0, red=False), car_state=cs(), lead_one=NO_LEAD,
              v_ego=0.0, a_ego=0.0, v_cruise=10.0, mono_time=None)
  assert ts.state == lts.STOPPED            # 綠燈確認 0.2 s + grace 0.5 s 還沒到
  for _ in range(20):
    ts.update(enabled=True, model=make_model(50.0, 0.0, red=False), car_state=cs(), lead_one=NO_LEAD,
              v_ego=0.0, a_ego=0.0, v_cruise=10.0, mono_time=None)
  assert ts.state == lts.CRUISE and ts.obstacle_m is None


def test_left_blinker_keeps_stopped_on_green():
  ts = lts.TrafficStop()
  run(ts, 30 / 3.6, 60.0, 400)
  for _ in range(40):
    ts.update(enabled=True, model=make_model(50.0, 0.0, red=False), car_state=cs(left=True), lead_one=NO_LEAD,
              v_ego=0.0, a_ego=0.0, v_cruise=10.0, mono_time=None)
  assert ts.state == lts.STOPPED


def test_model_switch_mid_approach_keeps_stop_and_blocks_new_entry():
  ts = lts.TrafficStop()
  hist = run(ts, 50 / 3.6, 120.0, 600, big_fn=lambda i: i >= 150)
  assert hist[-1][0] == lts.STOPPED
  # 切換後 1 s 內不新進場
  ts2 = lts.TrafficStop()
  hist2 = run(ts2, 50 / 3.6, 150.0, 30, big_fn=lambda i: i >= 1,
              red_fn=lambda i, pos, v: i >= 2)
  assert all(h[0] == lts.CRUISE for h in hist2[:20])


def test_frame_drop_blocks_entry():
  ts = lts.TrafficStop()
  hist = run(ts, 50 / 3.6, 120.0, 40, drop_fn=lambda i: 0.5)
  assert all(h[0] == lts.CRUISE for h in hist)


def test_gas_cancels_and_suppresses_10s():
  ts = lts.TrafficStop()
  run(ts, 50 / 3.6, 120.0, 60)
  assert ts.state == lts.STOPPING
  ts.update(enabled=True, model=make_model(80.0, 12.0), car_state=cs(gas=True), lead_one=NO_LEAD,
            v_ego=12.0, a_ego=0.0, v_cruise=14.0, mono_time=None)
  assert ts.state == lts.CRUISE and ts.gas_suppress_t > 9.0


def test_lead_near_stop_point_cancels():
  ts = lts.TrafficStop()
  run(ts, 50 / 3.6, 120.0, 60)
  assert ts.state == lts.STOPPING
  lead = NS(present=True, dRel=ts.x_raw + 1.0)
  ts.update(enabled=True, model=make_model(ts.x_raw, 12.0), car_state=cs(), lead_one=lead,
            v_ego=12.0, a_ego=0.0, v_cruise=14.0, mono_time=None)
  assert ts.state == lts.CRUISE


def test_disabled_never_outputs():
  ts = lts.TrafficStop()
  m = make_model(60.0, 10.0)
  for _ in range(50):
    ts.update(enabled=False, model=m, car_state=cs(), lead_one=NO_LEAD, v_ego=10.0, a_ego=0.0, v_cruise=14.0)
  assert ts.obstacle_m is None and ts.state == lts.CRUISE


def test_distance_adjust_sign_positive_stops_further_back():
  a = run(lts.TrafficStop(), 40 / 3.6, 100.0, 600, adj=0.0)[-1][2]
  b = run(lts.TrafficStop(), 40 / 3.6, 100.0, 600, adj=2.0)[-1][2]
  assert a - b == pytest.approx(2.0, abs=0.6)


# ── 第三階段：opview 路口先驗（D11）────────────────────────────────
def _rec(t, kind="signal", sig_m=None, jn_m=None):
  return {"t": t, "mode": None, "kind": kind, "sig_m": sig_m, "jn_m": jn_m}


def test_opview_record_dead_reckons_and_reads_jn():
  age, nodes = lts.opview_nodes_from_record(_rec(10.0, "signal", 100.0, jn_m=60.0), now=10.5, v_ego=10.0)
  assert age == pytest.approx(0.5)
  assert nodes == [("signal", pytest.approx(95.0)), ("junction", pytest.approx(55.0))]
  assert lts.opview_nodes_from_record(None, 1.0, 10.0) == (None, [])
  assert lts.opview_nodes_from_record({"mode": None}, 1.0, 10.0) == (None, [])
  # 沒有路口：kind / sig_m 都是 None
  assert lts.opview_nodes_from_record(_rec(1.0, None, None), 1.2, 10.0)[1] == []


@pytest.mark.parametrize("kind", ["signal", "crossing", "junction", "rail"])
def test_opview_gate_any_intersection_kind_matches(kind):
  g, d = lts.opview_gate(60 / 3.6, 90.0, 0.3, [(kind, 100.0)])
  assert g == lts.GATE_MATCH and d == 100.0


def test_opview_gate_rules():
  v = 60 / 3.6
  assert lts.opview_gate(35 / 3.6, 90.0, 0.3, [])[0] == lts.GATE_OFF          # 50 km/h 以下不看
  assert lts.opview_gate(45 / 3.6, 90.0, 0.3, [])[0] == lts.GATE_OFF
  assert lts.opview_gate(50 / 3.6, 90.0, 0.3, [])[0] == lts.GATE_OFF          # 剛好 50 也不看
  assert lts.opview_gate(v, 90.0, None, [])[0] == lts.GATE_STALE              # 沒有 opview
  assert lts.opview_gate(v, 90.0, 3.0, [])[0] == lts.GATE_STALE               # 2 s 沒收到
  assert lts.opview_gate(v, 90.0, 0.3, [])[0] == lts.GATE_BLOCK               # 在線但前方沒路口
  assert lts.opview_gate(v, 90.0, 0.3, [("signal", 200.0)])[0] == lts.GATE_MATCH   # 路口前有車陣
  assert lts.opview_gate(v, 90.0, 0.3, [("signal", 260.0)])[0] == lts.GATE_BLOCK   # 路口比停止點遠太多
  assert lts.opview_gate(v, 90.0, 0.3, [("signal", 30.0)])[0] == lts.GATE_MATCH    # 近的綠燈、下一個紅燈：手機只回報近的
  assert lts.opview_gate(v, 90.0, 0.3, [("spdcam", 95.0)])[0] == lts.GATE_BLOCK    # 不是路口的種類不算
  g, d = lts.opview_gate(v, 90.0, 0.3, [("signal", 300.0), ("junction", 110.0)])   # jn_m 補上沒標號誌的路口
  assert g == lts.GATE_MATCH and d == 110.0


def _run_with_opview(opview_fn, v0=60 / 3.6, line=120.0, steps=200):
  ts, v, pos, mono = lts.TrafficStop(), v0, 0.0, 0
  for i in range(steps):
    ts.update(enabled=True, model=make_model(line - pos, v), car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0,
              v_cruise=v0, mono_time=mono, opview=opview_fn(line - pos))
    pos += v * 0.05
    mono += int(0.05e9)
  return ts


def test_opview_block_keeps_cruise_above_50():
  ts = _run_with_opview(lambda rem: (0.3, []), steps=60)
  assert ts.state == lts.CRUISE and ts.reason == "opview_no_junction" and ts.opview_gate == lts.GATE_BLOCK


def test_opview_match_allows_entry():
  ts = _run_with_opview(lambda rem: (0.3, [("junction", rem + 10.0)]), steps=60)
  assert ts.state == lts.STOPPING and ts.opview_gate == lts.GATE_MATCH


def test_opview_stale_falls_back_to_model():
  ts = _run_with_opview(lambda rem: (5.0, []), steps=60)
  assert ts.state == lts.STOPPING and ts.opview_gate == lts.GATE_STALE


def test_opview_gate_ignored_below_50kph():
  ts = _run_with_opview(lambda rem: (0.3, []), v0=45 / 3.6, line=80.0, steps=60)
  assert ts.state == lts.STOPPING and ts.opview_gate == lts.GATE_OFF


def test_opview_never_cancels_running_stop():
  # 先在 opview 在線、對得上時進場；之後 opview 改成說沒有路口 -> 已在停的事件不取消
  calls = {"n": 0}
  def fn(rem):
    calls["n"] += 1
    return (0.3, [("signal", rem)]) if calls["n"] < 40 else (0.3, [])
  ts = _run_with_opview(fn, steps=400)
  assert ts.state in (lts.STOPPING, lts.STOPPED)


# ── D12：路口（opview）+ 停止線（模型）-> 收油滑行 ──────────────────
def _coast_run(opview_fn, v0=50 / 3.6, line=122.0, steps=60, red_fn=lambda i: True, gas_fn=lambda i: False,
               lead=NO_LEAD, grade=0.0):
  ts, pos, hist = lts.TrafficStop(), 0.0, []
  for i in range(steps):
    ts.update(enabled=True, model=make_model(line - pos, v0, red=red_fn(i), grade=grade), car_state=cs(gas=gas_fn(i)),
              lead_one=lead, v_ego=v0, a_ego=0.0, v_cruise=v0, mono_time=int(i * 0.05e9), opview=opview_fn(i, line - pos))
    pos += v0 * 0.05
    hist.append(ts.coast)
  return ts, hist


AT_LINE = lambda i, rem: (0.3, [("signal", rem + 5.0)])  # noqa: E731


def test_coast_starts_before_brake_point():
  ts, hist = _coast_run(AT_LINE, steps=15)
  first = hist.index(True)
  assert 0.25 <= first * 0.05 <= 0.4           # 0.3 s 確認
  assert ts.obstacle_m is None                 # 還沒到煞車點就已經在滑行


@pytest.mark.parametrize("opview_fn", [
  lambda i, rem: None,                                   # 先驗關閉
  lambda i, rem: (None, []),                             # 沒收過 opview
  lambda i, rem: (5.0, [("signal", rem)]),               # opview 斷線
  lambda i, rem: (0.3, []),                              # 前方沒路口
  lambda i, rem: (0.3, [("signal", 299.0)]) if rem < 110 else (0.3, []),   # 路口離停止線太遠
  lambda i, rem: (0.3, [("spdcam", rem)]),               # 不是路口
])
def test_coast_needs_opview_junction(opview_fn):
  assert not any(_coast_run(opview_fn)[1])


def test_coast_needs_model_stop_line():
  assert not any(_coast_run(AT_LINE, red_fn=lambda i: False)[1])   # 有路口但綠燈：不收油


def test_coast_not_with_lead_or_low_speed_or_crest():
  assert not any(_coast_run(AT_LINE, lead=NS(present=True, dRel=40.0, vLead=4.0))[1])
  assert not any(_coast_run(AT_LINE, v0=18 / 3.6, line=60.0)[1])
  assert not any(_coast_run(AT_LINE, grade=0.03)[1])


def test_coast_released_by_green_and_opview_mismatch():
  _, h = _coast_run(AT_LINE, steps=80, red_fn=lambda i: i < 30)
  assert h[29] and not h[55] and not h[-1]    # 模型終點速度平均 0.5 s + 0.5 s 確認
  _, h = _coast_run(lambda i, rem: AT_LINE(i, rem) if i < 30 else (0.3, []), steps=60)
  assert h[29] and h[-1]                                          # 模型仍明確要停：路口資料消失也不放掉（號誌漏標）
  _, h = _coast_run(lambda i, rem: AT_LINE(i, rem) if i < 30 else (5.0, []), steps=60)
  assert all(h[29:])                                              # 斷線不影響已確認的滑行


def test_gas_ends_coast_and_suppresses():
  _, h = _coast_run(AT_LINE, line=300.0, v0=60 / 3.6, steps=20)
  assert not any(h)                                               # 超過 200 m / 模型看不到停止點：不收油
  _, h = _coast_run(AT_LINE, steps=100, gas_fn=lambda i: i == 30)
  assert h[29] and not any(h[30:])


def test_approach_candidate_is_jerk_limited_and_leaves_cleanly():
  """D23：獨立候選，漸進壓低、漸進放開，追上巡航就退出。"""
  a, tgt = None, 1.0
  for _ in range(200):
    n = lts.approach_candidate(a, -0.3, 1.5, tgt, 1.0, 0.05)
    assert n is not None and tgt - n <= 0.05 + 1e-9
    a = tgt = n
  assert a == pytest.approx(-0.3)
  for _ in range(200):                                                      # 放開：不會突然加油
    n = lts.approach_candidate(a, None, 1.5, a, 1.0, 0.05)
    if n is None:
      break
    assert 0.0 < n - a <= 0.05 + 1e-9
    a = n
  assert n is None and a > 1.4
  assert lts.approach_candidate(None, None, 1.5, 0.0, 1.0, 0.05) is None    # 沒啟動：不參與


def test_approach_candidate_never_reduces_braking():
  assert lts.approach_candidate(None, -0.3, -0.5, -2.0, 1.0, 0.05) <= -0.5   # 巡航本來就在煞 -> 不會比它少
  assert lts.approach_candidate(-1.2, -0.3, -1.2, -1.0, 1.0, 0.05) <= -1.15


# ── D12 輕煞 / D13 opview 停止線（數字來自 2026-12-22 兩段實車 log）────────
def _far_model(v0, x_end, v_end):
  """模型 10 s 視野內還在減速、沒有停下。"""
  m = make_model(1.0, v0)
  m.position.x = [x_end * (i / (N - 1)) for i in range(N)]
  m.velocity.x = [v0 + (v_end - v0) * (i / (N - 1)) for i in range(N)]
  return m


def _far_run(v_kph, x_end, v_end_kph, node, steps=30):
  ts, v = lts.TrafficStop(), v_kph / 3.6
  for i in range(steps):
    ts.update(enabled=True, model=_far_model(v, x_end, v_end_kph / 3.6), car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0,
              v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", node - v * 0.05 * i)]))
  return ts


def test_fast_light_brakes_slow_coasts_only_when_needed():
  fast = _far_run(67, 122, 5, 200.0)
  slow = _far_run(30, 74, 8, 90.0)
  assert fast.coast and fast.light_brake == pytest.approx(-1.45, abs=0.06)
  assert slow.coast and slow.light_brake is None
  assert not _far_run(40, 140, 20, 160.0).coast   # D19a：太遠不收油


def test_light_brake_needs_strong_model_evidence():
  ts = _far_run(67, 100, 56, 180.0)           # 模型只規劃小幅減速（84%）：只滑行
  assert ts.coast and ts.light_brake is None


@pytest.mark.parametrize("kph,active", [(81, True), (90, True), (110, True), (129, True), (131, False)])
def test_coast_speed_limit_130(kph, active):
  ts = _far_run(kph, 180, 20, 200.0)          # D18：滑行 / 輕煞到 130
  assert ts.coast is active and (ts.light_brake is not None) is active


@pytest.mark.parametrize("kph,red", [(81, True), (83, False), (110, False)])
def test_stop_line_speed_limit_stays_82(kph, red):
  ts, v = lts.TrafficStop(), kph / 3.6
  for i in range(20):
    ts.update(enabled=True, model=_far_model(v, 140, 0.0), car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0,
              v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", 150.0)]))
  assert (ts.traffic_state == lts.RED) is red
  assert ts.stop_sure is red
  if not red:
    assert ts.state == lts.CRUISE and ts.obstacle_m is None and ts.coast   # 只減速，不給 MPC 停止線


def test_light_brake_is_capped():
  assert _far_run(67, 110, 20, 120.0).light_brake == -lts.LIGHT_MAX


@pytest.mark.parametrize("node", [10.0, 60.0, 120.0, 180.0, 240.0])
def test_stop_point_never_depends_on_opview_distance(node):
  """台灣：近的綠燈、下一個紅燈 / 巷口密集 / 路口前有車陣。路口在哪裡都不能改變停止點與煞車力道。"""
  def run_at(n):
    ts, v = lts.TrafficStop(), 67 / 3.6
    for i in range(30):
      ts.update(enabled=True, model=_far_model(v, 100, 20 / 3.6), car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0,
                v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", n)]))
    return ts
  a, b = run_at(node), run_at(110.0)
  assert a.coast and a._model_stop() == b._model_stop() and a.light_brake == b.light_brake
  assert a.obstacle_m == b.obstacle_m
  assert a._model_stop() <= a.x_rl + lts.MODEL_EXTEND_MAX_M


@pytest.mark.parametrize("kph", [40, 60, 80])
def test_coast_starts_within_time_limit(kph):
  v = kph / 3.6                               # D19a：HOLD_MAX_TIME_S 外不啟動，以內才啟動
  assert not _far_run(kph, v * 10.6, 0, v * 11.0, steps=6).coast
  ts = _far_run(kph, v * 8.0, 0, v * 8.5)
  assert ts.coast


def test_no_coast_when_already_slow_and_far():
  assert not _far_run(22, 100, 9, 120.0).coast   # D19a：不需要減速就不收油


def _approach(v0_kph, line, lead=False, adj=0.0):
  """車子只照滑行 / 輕煞減速，回傳每幀 (車速 kph, 輕煞, coast)。"""
  ts, v, x, out = lts.TrafficStop(), v0_kph / 3.6, 0.0, []
  for i in range(1200):
    rem = max(line - x, 0.5)
    m = _far_model(v, min(rem, v * 10.0), 0.0 if rem < v * 5 else v * 0.5)
    ts.update(enabled=True, model=m, car_state=cs(), lead_one=NS(present=True, dRel=rem + 6.0, vLead=0.0) if lead else NO_LEAD,
              v_ego=v, a_ego=0.0, v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", rem)]), distance_adjust_m=adj)
    out.append((v * 3.6, ts.light_brake, ts.coast))
    a = (ts.light_brake if ts.light_brake is not None else -0.3) if ts.coast else 0.0
    v = max(0.0, v + a * 0.05)
    x += v * 0.05
    if v < 0.3:
      break
  return out, line - x


@pytest.mark.parametrize("lead", [False, True])
def test_light_brake_only_fades_out_at_low_speed(lead):
  out, _ = _approach(45, 90.0, lead)
  on = next(i for i, o in enumerate(out) if o[1] is not None)
  tail = out[on:]
  assert all(o[1] is not None for o in tail if o[0] > lts.LIGHT_NO_INCREASE_KPH)    # D19b：12 km/h 以上中途不放掉
  low = [o[1] for o in tail if o[0] < lts.LIGHT_NO_INCREASE_KPH - 0.5 and o[1] is not None]
  assert low and all(b >= a - 1e-9 for a, b in pairwise(low))                       # 低速只放鬆不加重
  assert all(b - a < 0.1 for a, b in pairwise(low))                                 # D19e：逐漸放，不突然放
  assert not any(b[1] is not None for a, b in pairwise(tail) if a[1] is None)       # 放完不再煞


def test_light_brake_not_faded_before_mpc_takes_over():
  ts, v = lts.TrafficStop(), 10 / 3.6
  ts.coast, ts.light_brake = True, -0.6
  for i in range(10):
    ts.update(enabled=True, model=_far_model(v, 14.0, 0.0), car_state=cs(steer=60.0), lead_one=NO_LEAD, v_ego=v, a_ego=0.0,
              v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", 20.0)]))
    assert ts.obstacle_m is None and ts.light_brake is not None and ts.light_brake <= -0.3


def test_coasted_event_blends_cp_distance():
  ts = lts.TrafficStop()                                           # D19f：介於模型停止點和 cp 縮短之間
  ts.x_rl, ts.model_v = 80.0, 0.0
  cp = ts._event_distance(60.0)
  assert cp == lts.virtual_stop_distance(80.0, 60.0) < 80.0         # 沒有提前減速：完全照原版
  ts._coasted = True
  assert ts._event_distance(60.0) == pytest.approx(lts.COASTED_CP_BLEND * cp + (1 - lts.COASTED_CP_BLEND) * 80.0)


def test_offset_applies_to_light_brake():
  near, far = (next(o[1] for o in _approach(45, 90.0, adj=adj)[0] if o[1] is not None) for adj in (-4.0, 4.0))
  assert far < near                                                # D19d：正值停更後面 -> 煞得較多


def test_queue_before_junction_still_enters_and_brakes():
  ts = _run_with_opview(lambda rem: (0.3, [("signal", rem + 112.0)]), steps=60)   # 車陣排到線前 90 m
  assert ts.state == lts.STOPPING and ts.opview_gate == lts.GATE_MATCH


def test_light_brake_kept_when_lead_is_recognized():
  ts = _far_run(67, 118, 8, 200.0)
  assert ts.light_brake is not None
  v = 67 / 3.6
  for i in range(30, 60):
    ts.update(enabled=True, model=_far_model(v, 110, 15 / 3.6), car_state=cs(), lead_one=NS(present=True, dRel=112.0), v_ego=v,
              a_ego=0.0, v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", 200.0 - v * 0.05 * i)]))
  assert ts.coast and ts.light_brake is not None


def _lead_run(v_lead, d_rel=150.0):
  ts, v = lts.TrafficStop(), 67 / 3.6
  for i in range(30):
    ts.update(enabled=True, model=_far_model(v, 165, 40 / 3.6), car_state=cs(), lead_one=NS(present=True, dRel=d_rel - v * 0.05 * i, vLead=v_lead),
              v_ego=v, a_ego=0.0, v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", 240.0 - v * 0.05 * i)]))
  return ts


def test_stationary_queue_known_from_start_slows_early():
  ts = _lead_run(0.0, d_rel=140.0)
  assert ts.coast and ts.light_brake is not None
  assert ts.light_brake < _lead_run(0.0, d_rel=155.0).light_brake     # 以車尾為停止點上限：車越近煞越多
  assert ts.state == lts.CRUISE and ts.obstacle_m is None             # MPC 停止線仍不進場，由前車 MPC 負責


def test_moving_lead_is_left_to_mpc():
  assert not _lead_run(8.0).coast


# ── D14 彎道不作動（A / B 原本的規則）/ D16 前車闖紅燈 ─────────────────
def test_curve_does_not_act():
  ts, v = lts.TrafficStop(), 50 / 3.6
  for i in range(30):
    m = make_model(80.0, v)
    m.position.y = [8.0 * k / (N - 1) for k in range(N)]          # 終點左右偏移 8 m
    ts.update(enabled=True, model=m, car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0, v_cruise=v,
              mono_time=int(i * 0.05e9), opview=(0.1, [("signal", 100.0)]))
  assert ts.state == lts.CRUISE and not ts.coast


@pytest.mark.parametrize("d_lead", [30.0, 78.0, 110.0])
def test_do_not_follow_running_lead_through_red(d_lead):
  v = 50 / 3.6
  def go(v_lead, red=True):
    ts = lts.TrafficStop()
    for i in range(30):
      m = make_model(80.0, v) if red else _far_model(v, 125, 40 / 3.6)
      ts.update(enabled=True, model=m, car_state=cs(), lead_one=NS(present=True, dRel=d_lead, vLead=v_lead), v_ego=v,
                a_ego=0.0, v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", 100.0)]))
    return ts
  assert go(12.0).state == lts.STOPPING             # 前車照開、模型規劃停下：不跟
  assert go(12.0, red=False).state == lts.CRUISE    # 一般跟車
  assert go(3.0).state == lts.CRUISE                # 慢速前車：交給 MPC 跟車


def test_sudden_shorter_stop_point_is_followed_quickly():
  """log 06：停止點 132 m 突然變 58 m。"""
  ts, v = lts.TrafficStop(), 54 / 3.6
  for i in range(60):
    m = _far_model(v, 132, 39 / 3.6) if i < 30 else make_model(75.0 - v * 0.05 * (i - 30), v)
    ts.update(enabled=True, model=m, car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0, v_cruise=v, mono_time=int(i * 0.05e9),
              opview=(0.1, [("signal", 90.0)]))
  assert ts.x_rl == pytest.approx(75.0 - v * 0.05 * 29, abs=6.0) and ts.obstacle_m is not None


def test_no_junction_never_slows_above_50():
  """opview 的用途：擋掉錯誤的停止線。"""
  ts = _run_with_opview(lambda rem: (0.3, []), steps=60)
  assert ts.state == lts.CRUISE and not ts.coast


def test_alley_before_stop_point_is_not_evidence():
  """log 053：巷口 65 m、模型停止點 104 m -> 不動作；同距離的號誌路口照樣算。"""
  assert lts.opview_gate(55 / 3.6, 104.0, 0.1, [("junction", 65.0)])[0] == lts.GATE_BLOCK
  assert lts.opview_gate(55 / 3.6, 104.0, 0.1, [("signal", 65.0)])[0] == lts.GATE_MATCH
  assert lts.opview_gate(55 / 3.6, 104.0, 0.1, [("junction", 110.0)])[0] == lts.GATE_MATCH
  for kind, act in (("junction", False), ("signal", True)):
    ts, v = lts.TrafficStop(), 55 / 3.6
    for i in range(30):
      ts.update(enabled=True, model=_far_model(v, 104, 21 / 3.6), car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0, v_cruise=v,
                mono_time=int(i * 0.05e9), opview=(0.1, [(kind, 65.0)]))
    assert ts.coast == act and (ts.state == lts.STOPPING) == act


@pytest.mark.parametrize("gap,state", [(3.0, lts.CRUISE), (3.9, lts.CRUISE), (4.1, lts.CRUISE), (6.0, lts.CRUISE), (20.0, lts.STOPPING)])
def test_stop_point_just_behind_lead_is_handed_to_lead(gap, state):
  """D20a：停止點就在前車後面 -> 一律交給前車；離前車很遠 = 真的停止線，不放手。"""
  ts, v = lts.TrafficStop(), 40 / 3.6
  for i in range(40):
    rem = 60.0 - v * 0.05 * i
    lead = NO_LEAD if i < 15 else NS(present=True, dRel=rem + gap, vLead=0.0)   # 先進停等，之後才認出前車
    ts.update(enabled=True, model=make_model(rem, v), car_state=cs(), lead_one=lead, v_ego=v, a_ego=0.0, v_cruise=v, mono_time=int(i * 0.05e9))
    if i == 14:
      assert ts.state == lts.STOPPING
  assert ts.state == state


def test_slowing_lead_does_not_deduct_the_gap_twice():
  """D20b：前車還在減速時，停止點已含車距，輕煞不可以比「停在前車預計停下位置後 8 m」更重。"""
  v, lead_v, d_rel = 28 / 3.6, 24 / 3.6, 18.0
  tail = d_rel + lead_v ** 2 / (2 * lts.LEAD_STOP_DECEL)
  def go(vl):
    ts = lts.TrafficStop()
    for i in range(30):
      ts.update(enabled=True, model=make_model(tail - 4.0, v), car_state=cs(), lead_one=NS(present=True, dRel=d_rel, vLead=vl), v_ego=v,
                a_ego=0.0, v_cruise=v, mono_time=int(i * 0.05e9), opview=(0.1, [("signal", 60.0)]))
    return ts
  assert go(lead_v).light_brake == pytest.approx(-min(v ** 2 / (2 * (tail - lts.LIGHT_MARGIN_M)), lts.LIGHT_MAX), abs=0.05)
  far = go(70 / 3.6)                      # 前車快速離開（搶黃燈）：不採用前車位置
  assert far.light_brake < go(lead_v).light_brake


def _lead_dropout(still_steps, gone_steps, vlead=0.0, gas=False):
  """前車出現 still_steps 幀後消失 gone_steps 幀；停止點在車尾後 4 m。"""
  ts, v = lts.TrafficStop(), 30 / 3.6
  for i in range(still_steps + gone_steps):
    d = 45.0 + (vlead - v) * 0.05 * i
    lead = NS(present=True, dRel=d, vLead=vlead) if i < still_steps else NO_LEAD
    ts.update(enabled=True, model=make_model(max(d - 4.0, 1.0), v), car_state=cs(gas=gas and i >= still_steps), lead_one=lead, v_ego=v, a_ego=0.0,
              v_cruise=v, mono_time=int(i * 0.05e9))
  return ts, d


def test_short_lead_dropout_keeps_the_same_target():
  """D21：靜止前車斷 0.9 s -> 不改用停止線，MPC 障礙物留在原本的車尾。"""
  ts, d = _lead_dropout(20, 18)
  assert ts.state == lts.CRUISE and ts.obstacle_m == pytest.approx(d, abs=0.5)


def test_lead_dropout_hold_limits():
  assert _lead_dropout(3, 5)[0].obstacle_m is None                  # 閃一下的假目標：不煞
  assert _lead_dropout(20, 5, vlead=4.0)[0].obstacle_m is None      # 行進中的前車：不當障礙物
  assert _lead_dropout(20, 5, gas=True)[0].obstacle_m is None       # 踩油門：不煞
  ts, _ = _lead_dropout(20, 45)                                     # 超過 1.5 s：視為離開，停止線可重新進場
  assert ts._lead_mem is None and ts.state == lts.STOPPING


def test_lead_memory_is_cleared_when_disabled_or_model_invalid():
  ts, _ = _lead_dropout(20, 5)
  assert ts.obstacle_m is not None
  bad = NS(position=NS(x=[], y=[], z=[]), velocity=NS(x=[]))
  ts.update(enabled=True, model=bad, car_state=cs(), lead_one=NO_LEAD, v_ego=8.0, a_ego=0.0, v_cruise=8.0, mono_time=int(2e9))
  assert ts.obstacle_m is None
  ts.update(enabled=False, model=bad, car_state=cs(), lead_one=NO_LEAD, v_ego=8.0, a_ego=0.0, v_cruise=8.0, mono_time=int(2.05e9))
  assert ts._lead_mem is None and ts.obstacle_m is None


def _start_stage(kph, dist):
  """靜止前車在 dist m，固定距離與車速跑 1 s。回傳階段：none / hold（不加速）/ coast（收油）/ brake（輕煞）。"""
  ts, v = lts.TrafficStop(), kph / 3.6
  for i in range(20):
    ts.update(enabled=True, model=make_model(dist - 4.0, v), car_state=cs(), lead_one=NS(present=True, dRel=dist, vLead=0.0), v_ego=v, a_ego=0.0,
              v_cruise=v, mono_time=int(i * 0.05e9))
  if not ts.coast:
    return "none"
  return "brake" if ts.light_brake is not None else "hold" if ts.hold_speed else "coast"


@pytest.mark.parametrize("kph,hold,coast,brake", [(30, 62, 50, 35), (40, 95, 70, 55), (50, 125, 93, 80)])
def test_start_distance_depends_on_speed(kph, hold, coast, brake):
  """D22：遠處只不加速 -> 收油 -> 輕煞。"""
  assert [_start_stage(kph, d) for d in (hold, coast, brake)] == ["hold", "coast", "brake"]


def test_40_and_50_kph_do_not_start_at_the_same_distance():
  assert _start_stage(50, 80) == "brake" and _start_stage(40, 80 - 5) == "coast"


@pytest.mark.parametrize("kph", [50, 60, 70])
def test_no_slowing_beyond_time_limit(kph):
  """D24：COAST_MAX_TIME_S 以外只不加速，不收油也不輕煞；和距離表取較近的。"""
  v = kph / 3.6
  limit = min(v * lts.COAST_MAX_TIME_S, float(np.interp(kph, lts.START_BP_KPH, lts.COAST_START_M)))
  assert _start_stage(kph, limit + 3.0) == "hold"
  assert _start_stage(kph, limit - 3.0) in ("coast", "brake")
