"""lon_traffic_stop 原型的閉迴路測試（純 python，不需 acados）。

車輛模型是簡化的「MPC 代理」：有障礙物時以停在 obstacle - STOP_DISTANCE 所需的減速度煞車
（上限 3.5），沒有障礙物時維持車速。只驗證狀態機與距離推算，不代表真實 MPC 曲線。
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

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


NO_LEAD = NS(present=False, dRel=0.0, vLead=0.0, modelProb=0.0)


def lead(d, v=8.0, prob=0.9):
  return NS(present=True, dRel=d, vLead=v, modelProb=prob)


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
  # D25：停在模型停止點前約 1.5 m（相機到車頭）+ MPC 剩餘的 1～2 m（A / B 約 7.5 m）
  assert 1.5 <= 120.0 - final_pos <= 5.0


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
  assert ts.state == lts.CRUISE and ts.gas_suppress_t == pytest.approx(lts.GAS_SUPPRESS_S)


def test_lead_near_stop_point_cancels():
  ts = lts.TrafficStop()
  run(ts, 50 / 3.6, 120.0, 60)
  assert ts.state == lts.STOPPING
  near = lead(ts.x_raw + 1.0)
  ts.update(enabled=True, model=make_model(ts.x_raw, 12.0), car_state=cs(), lead_one=near,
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
  assert lts.opview_gate(v, 90.0, 0.3, [("signal", 200.0)])[0] == lts.GATE_BLOCK   # 路口比停止點遠太多
  assert lts.opview_gate(v, 90.0, 0.3, [("signal", 50.0)])[0] == lts.GATE_BLOCK    # 路口比停止點近太多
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


# ── D12～D14：距離濾波器只收停車幀 / 用完歸零 / 鎖存前確認 ─────────────
def _step(ts, remaining, v, red=True, mono=None):
  ts.update(enabled=True, model=make_model(remaining, v, red=red), car_state=cs(), lead_one=NO_LEAD,
            v_ego=v, a_ego=0.0, v_cruise=14.0, mono_time=mono)


def _red_until_stopping(ts, rem, v):
  for _ in range(20):
    rem -= v * 0.05
    _step(ts, rem, v)
    if ts.state == lts.STOPPING:
      return rem
  raise AssertionError("never entered STOPPING")


def test_first_red_frame_not_polluted_by_go_plan():
  ts = lts.TrafficStop()
  for _ in range(40):
    _step(ts, 0.0, 12.0, red=False)
  assert _red_until_stopping(ts, 80.0, 12.0) == pytest.approx(ts.x_rl, abs=0.1)


def test_late_red_after_go_plan_is_left_to_e2e():
  ts = lts.TrafficStop()
  for _ in range(40):
    _step(ts, 0.0, 14.0, red=False)
  rem = 30.0
  for _ in range(20):
    rem -= 14.0 * 0.05
    _step(ts, rem, 14.0)
    assert ts.obstacle_m is None
  assert ts.state == lts.CRUISE and ts.reason == "entry_too_late"


@pytest.mark.parametrize("remaining", [20.0, 14.0, 9.0, 3.0])
def test_go_burst_at_low_speed_never_moves_stop_line_forward(remaining):
  ts, v, rem = lts.TrafficStop(), 8.0, 60.0
  while rem > remaining:
    v = max(2.5, v - 1.6 * 0.05) if rem < remaining + 22.0 else v
    rem -= v * 0.05
    _step(ts, rem, v)
  assert ts.state == lts.STOPPING
  before = ts.stop_dist_m      # 不受閘門影響；遠一點時可能還沒鎖存
  for i in range(30):
    rem = max(0.0, rem - 2.5 * 0.05)
    _step(ts, rem, 2.5, red=i >= 6)
    assert ts.stop_dist_m is not None and ts.stop_dist_m <= before + 0.5


def test_short_red_flicker_does_not_give_obstacle():
  ts = lts.TrafficStop()
  for _ in range(20):
    _step(ts, 0.0, 12.0, red=False)
  _red_until_stopping(ts, 65.0, 12.0)
  for _ in range(20):
    _step(ts, 0.0, 12.0, red=False)
    assert ts.obstacle_m is None
  assert ts.state == lts.CRUISE


def test_near_biased_never_moves_the_line_further():
  for v in (0.0, 5.0, 14.0, 22.0):
    for x in (0.0, 5.0, 20.0, 50.0, 120.0):
      assert lts.near_biased(x, v) <= x + 1e-6
  assert lts.near_biased(100.0, 100 / 3.6) == pytest.approx(85.0)


def test_disable_clears_filter():
  ts = lts.TrafficStop()
  for _ in range(10):
    _step(ts, 100.0, 12.0)
  ts.update(enabled=False, model=make_model(100.0, 12.0), car_state=cs(), lead_one=NO_LEAD, v_ego=12.0, a_ego=0.0, v_cruise=14.0)
  _step(ts, 60.0, 12.0)
  assert ts.x_rl == pytest.approx(60.0, abs=0.1)


# ── D16 / D17：模型真的規劃到停下才進場；在那之前要求純 e2e ─────────────
def _far_model(x_end, v_ego, v_end):
  m = make_model(x_end, v_ego)
  m.velocity.x = [v_ego + (v_end - v_ego) * i / (N - 1) for i in range(N)]
  return m


def _far(ts, x_end, v, v_end, a=0.0, **kw):
  ts.update(enabled=True, model=_far_model(x_end, v, v_end), car_state=cs(), lead_one=kw.pop("lead", NO_LEAD),
            v_ego=v, a_ego=a, v_cruise=v, mono_time=None, **kw)


def test_far_plan_that_does_not_stop_yet_is_given_to_mpc():
  ts = lts.TrafficStop()
  for _ in range(20):
    _far(ts, 119.0, 18.3, 3.9)
  assert ts.state == lts.STOPPING and ts.obstacle_m is not None and ts.stop_dist_m < 119.0


def test_line_follows_fast_when_nearer_and_slowly_when_further():
  # 29 段 log：模型先說 84 m，0.5 s 後變 58 m（真正 38 m）
  def settle():
    ts = lts.TrafficStop()
    for _ in range(20):
      _step(ts, 84.0, 0.5 + 12.0)
    return ts
  near = settle()
  for _ in range(3):
    _step(near, 58.0, 12.5)
  assert near.x_rl <= 59.5
  far = settle()
  before = far.x_rl
  for _ in range(3):
    _step(far, 110.0, 12.5)
  assert far.x_rl < before + 10.0


def test_mpc_keeps_the_line_while_the_plan_hesitates():
  # 13 段 log：26 km/h 時末速 5～6 m/s（仍在減速），cp 會當成「走」而收回障礙物
  ts = lts.TrafficStop()
  for _ in range(10):
    _far(ts, 60.0, 9.0, 2.0)
  for _ in range(30):
    _far(ts, 55.0, 7.2, 5.5)
    assert ts.obstacle_m is not None
  for _ in range(20):
    _far(ts, 120.0, 7.2, 12.0)                                            # 真的要走：放開
  assert ts.state == lts.CRUISE and ts.reason == "green"


def test_stop_survives_braking_harder_than_1():
  ts = lts.TrafficStop()
  for _ in range(20):
    _far(ts, 110.0, 18.0, 3.5)
  for _ in range(20):
    _far(ts, 100.0, 17.0, 3.5, a=-1.6)
    assert ts.obstacle_m is not None and not ts.wants_e2e


def test_too_late_red_wants_e2e():
  ts = lts.TrafficStop()
  for _ in range(20):
    _step(ts, 30.0, 14.0)
  assert ts.state == lts.CRUISE and ts.reason == "entry_too_late" and ts.wants_e2e


def test_wants_e2e_off_when_not_needed():
  ts = lts.TrafficStop()
  for _ in range(20):
    _step(ts, 0.0, 14.0, red=False)
  assert not ts.wants_e2e                                   # 沒有紅燈
  for _ in range(20):
    _far(ts, 110.0, 18.0, 3.5, lead=lead(120.0))
  assert not ts.wants_e2e                                   # 有前車：交給跟車
  ts = lts.TrafficStop()
  for _ in range(20):
    _far(ts, 110.0, 18.0, 3.5, opview=(0.3, []))
  assert not ts.wants_e2e                                   # opview 在線且前方沒路口
  ts = lts.TrafficStop()
  rem = 60.0
  while not ts.latched:
    rem -= 0.5
    _step(ts, rem, 10.0)
  assert not ts.wants_e2e                                   # 已交給 MPC
  ts.update(enabled=False, model=make_model(50.0, 10.0), car_state=cs(), lead_one=NO_LEAD, v_ego=10.0, a_ego=0.0, v_cruise=14.0)
  assert not ts.wants_e2e


# ── D19 / D20：012 段 log，剩 9 m 時前車消失 / 雷達看到路口後面的車 ─────────────
@pytest.mark.parametrize("lead_msg", [NO_LEAD, lead(33.0)])
def test_enters_while_braking_when_lead_is_gone_or_beyond_the_line(lead_msg):
  ts = lts.TrafficStop()
  rem = 14.0
  for _ in range(10):
    rem -= 5.0 * 0.05
    ts.update(enabled=True, model=make_model(rem, 5.0), car_state=cs(), lead_one=lead_msg,
              v_ego=5.0, a_ego=-1.7, v_cruise=14.0)
  assert ts.state == lts.STOPPING and ts.obstacle_m is not None


def test_does_not_enter_behind_a_normal_lead():
  ts = lts.TrafficStop()
  rem = 40.0
  for _ in range(40):
    rem -= 8.0 * 0.05
    ts.update(enabled=True, model=make_model(rem, 8.0), car_state=cs(), lead_one=lead(rem + 5.0),
              v_ego=8.0, a_ego=-0.5, v_cruise=14.0)
    assert ts.obstacle_m is None


def test_slowing_down_without_a_stop_plan_does_not_enter():
  # B 的本意：測速照相等減速（規劃沒有要停）不啟動
  ts = lts.TrafficStop()
  for _ in range(20):
    _far(ts, 80.0, 14.0, 7.0, a=-1.5)
  assert ts.state == lts.CRUISE


def test_short_go_flicker_while_stopped_keeps_holding_and_real_go_releases():
  # 3109 段 log：紅燈停等中模型誤判「走」0.45 s
  ts = lts.TrafficStop()
  for _ in range(30):
    _step(ts, 2.0, 0.0)
  assert ts.state == lts.STOPPED
  for red in [False] * 9 + [True] * 20:
    _step(ts, 2.0, 0.0, red=red)
    assert ts.state == lts.STOPPED and ts.obstacle_m is not None
  for _ in range(20):
    _step(ts, 2.0, 0.0, red=False)
  assert ts.state == lts.CRUISE and ts.reason == "green"


def test_gas_tap_pauses_the_line_10s_and_keeps_e2e():
  # 018 段 log：接近紅燈時碰一下油門
  ts = lts.TrafficStop()
  rem, v = 100.0, 6.0
  first = None
  for i in range(260):
    rem -= v * 0.05
    ts.update(enabled=True, model=make_model(rem, v), car_state=cs(gas=i < 10), lead_one=NO_LEAD, v_ego=v, a_ego=0.0, v_cruise=14.0)
    if i < 10:
      assert ts.obstacle_m is None and not ts.wants_e2e      # 踩著油門：讓給駕駛
    elif ts.obstacle_m is None:
      assert ts.wants_e2e                                    # 放開後、停止線回來之前：純 e2e
    elif first is None:
      first = (i - 9) * 0.05
  assert first == pytest.approx(lts.GAS_SUPPRESS_S, abs=0.35)


def test_curve_slowdown_is_not_a_stop():
  # 04 段 log：39 km/h 過急彎，末速 0.62～0.75 倍車速，v5.3 誤當成停車
  ts = lts.TrafficStop()
  for i in range(100):
    _far(ts, 83.0, 10.8, 10.8 * (0.62 if i < 20 else 0.75))
    assert ts.state == lts.CRUISE and not ts.wants_e2e


def test_brief_deep_slowdown_then_curve_speed_is_released_quickly():
  ts = lts.TrafficStop()
  for _ in range(10):
    _far(ts, 80.0, 10.8, 5.5)           # 0.51 倍：先進場，但沒有真的規劃停下
  assert ts.state == lts.STOPPING
  for _ in range(22):
    _far(ts, 85.0, 10.8, 7.6)
  assert ts.state == lts.CRUISE


def _approach_with_parked_lead(jitter=0.0, gap=9.0, steps=60):
  ts, rem, v = lts.TrafficStop(), 80.0, 12.0
  for i in range(steps):
    rem -= v * 0.05
    ts.update(enabled=True, model=make_model(rem, v), car_state=cs(), v_ego=v, a_ego=0.0, v_cruise=14.0,
              lead_one=lead(rem + gap + (jitter if i % 4 < 2 else -jitter), 0.0))
  return ts


def test_parked_lead_just_past_the_plan_is_left_to_the_lead_mpc():
  ts = _approach_with_parked_lead(gap=8.0)       # 08 段：模型停止點在前車後約 7～10 m
  assert ts.state == lts.CRUISE
  assert ts.obstacle_m == pytest.approx(80.0 - 12.0 * 0.05 * 60 + 8.0, abs=1.0)      # D28：= 前車位置，不是停止線
  assert ts.wants_e2e                            # 交接時不讓 LBM 鬆煞車


def test_jumping_radar_target_does_not_take_over():
  ts = _approach_with_parked_lead(gap=16.0, jitter=5.0)      # 012 段：雷達目標前後亂跳
  assert ts.state == lts.STOPPING and ts.obstacle_m is not None


def test_brief_radar_dropouts_still_hand_over_to_the_parked_lead():
  # D27：雷達每 0.7 s 斷 3 幀，v5.4 會一直重新計時、不交給跟車
  ts, rem, v = lts.TrafficStop(), 80.0, 12.0
  for i in range(60):
    rem -= v * 0.05
    ts.update(enabled=True, model=make_model(rem, v), car_state=cs(), v_ego=v, a_ego=0.0, v_cruise=14.0,
              lead_one=NO_LEAD if i % 14 < 3 else lead(rem + 8.0, 0.0))
  assert ts.state == lts.CRUISE and ts.wants_e2e
  assert ts.obstacle_m == pytest.approx(rem + 8.0, abs=1.0)


def test_parked_lead_far_past_the_plan_keeps_the_line():
  ts = _approach_with_parked_lead(gap=28.0)      # 路口對面的車：停止線要保留
  assert ts.state == lts.STOPPING and ts.obstacle_m is not None


@pytest.mark.parametrize("gap", [12.5, 15.0, 19.0])
def test_mpc_line_stays_as_a_guard_when_the_parked_lead_is_further(gap):
  # D27：e2e 煞不夠時要有 MPC 停止線，但不能比模型停止點早停
  ts = _approach_with_parked_lead(gap=gap, steps=100)
  assert ts.state == lts.STOPPING and ts.parked_guard and ts.wants_e2e
  rem = 80.0 - 12.0 * 0.05 * 100
  assert rem < ts.obstacle_m < rem + 6.0 + 2.5


def test_handed_over_lead_does_not_flap():
  ts, rem, v, enters = lts.TrafficStop(), 80.0, 12.0, 0
  for i in range(110):
    rem -= v * 0.05
    prev = ts.state
    ts.update(enabled=True, model=make_model(rem, v), car_state=cs(), v_ego=v, a_ego=0.0, v_cruise=14.0,
              lead_one=lead(rem + (8.0 if i < 40 or i % 10 < 5 else 13.0), 0.0))
    enters += prev == lts.CRUISE and ts.state == lts.STOPPING
  assert enters <= 1


def test_lead_position_is_held_through_a_dropout_and_released_when_it_drives_off():
  # D28：100329 段 log 加斷訊：交給跟車後雷達斷訊，MPC 不能沒有目標
  ts = _approach_with_parked_lead(gap=8.0)
  rem, v = 80.0 - 12.0 * 0.05 * 60, 8.0
  for _ in range(4):                             # 斷訊 0.2 s
    rem -= v * 0.05
    ts.update(enabled=True, model=make_model(rem, v), car_state=cs(), v_ego=v, a_ego=0.0, v_cruise=14.0, lead_one=NO_LEAD)
    assert ts.obstacle_m == pytest.approx(rem + 8.0, abs=1.0)
  for i in range(12):                            # 前車開走
    ts.update(enabled=True, model=make_model(200.0, 8.0), car_state=cs(), v_ego=v, a_ego=0.0, v_cruise=14.0, lead_one=lead(rem + 8.0 + i, 5.0))
  assert ts.obstacle_m is None


def test_hard_stop_gets_the_mpc_gap_back_at_low_speed():
  # D29：重煞時高速不補，8 -> 3 m/s 之間補滿；不重煞的停車不變
  assert lts.mpc_gap(10.0, 3.0, 10.0) == 0.0
  assert lts.mpc_gap(10.0, 3.0, 5.5) == pytest.approx(lts.MPC_GAP_M / 2)
  assert lts.mpc_gap(5.0, 3.0, 2.0) == pytest.approx(lts.MPC_GAP_M)
  assert lts.mpc_gap(10.0, 1.0, 10.0) == lts.mpc_gap(10.0, 1.0, 2.0) == pytest.approx(lts.MPC_GAP_M)
  assert lts.mpc_gap(60.0, 3.0, 2.0) == 0.0


def test_invalid_model_frame_keeps_the_line_while_stopping():
  ts = lts.TrafficStop()
  rem, v = 60.0, 10.0
  for _ in range(20):
    rem -= v * 0.05
    ts.update(enabled=True, model=make_model(rem, v), car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0, v_cruise=14.0)
  before = ts.obstacle_m
  assert ts.state == lts.STOPPING and before is not None
  empty = NS(position=NS(x=[], y=[], z=[]), velocity=NS(x=[]), big=False, frameDropPerc=0.0)
  ts.update(enabled=True, model=empty, car_state=cs(), lead_one=NO_LEAD, v_ego=v, a_ego=0.0, v_cruise=14.0)
  assert ts.reason == "model_invalid" and ts.obstacle_m == pytest.approx(before - v * 0.05, abs=0.5)
