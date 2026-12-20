# 對應核心演算法：openpilot.selfdrive.controls.lib.lane_centering（Blendful 優化版）
# 這裡只測試「純演算法」層本身，lat_lane_centering.py 的參數讀取/預設值
# glue 邏輯測試請見 dragonpilot/selfdrive/controls/tests/test_lat_lane_centering.py
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.lane_centering import (
  LaneCenteringController,
  _BUILD_JERK,
  _RELEASE_JERK,
)


_V_EGO = 20.0
_XS = np.array([192.0 * ((i / 32.0) ** 2) for i in range(33)], dtype=float)


def _path(y, y_std=0.1, x=None):
  xs = _XS if x is None else np.asarray(x, dtype=float)
  ys = np.full_like(xs, float(y)) if np.isscalar(y) else np.asarray(y, dtype=float)
  stds = np.full_like(xs, float(y_std)) if np.isscalar(y_std) else np.asarray(y_std, dtype=float)
  return SimpleNamespace(x=xs.copy(), y=ys.copy(), yStd=stds.copy())


def _model(center=0.0, plan=0.0, k=0.0, left=None, right=None,
           probs=(0.9, 0.9), stds=(0.1, 0.1), width=3.6, path_std=0.1, lane_change=0):
  road = k * _XS ** 2 / 2.0
  if left is not None and right is not None:
    l_y = road + left
    r_y = road + right
  else:
    l_y = road + center - width / 2.0
    r_y = road + center + width / 2.0
  p_y = road + plan * np.clip(_XS / 10.0, 0.0, 1.0)
  return SimpleNamespace(
    laneLines=[_path(l_y - width), _path(l_y), _path(r_y), _path(r_y + width)],
    laneLineProbs=[0.0, float(probs[0]), float(probs[1]), 0.0],
    laneLineStds=[0.0, float(stds[0]), float(stds[1]), 0.0],
    position=_path(p_y, path_std),
    meta=SimpleNamespace(laneChangeState=lane_change),
  )


def _update(controller, model, *, offset=0.0, authority=0.8, enabled=True, active=True, valid=True,
            speed=_V_EGO, pause_on_signal=False, turn_signal_active=False, driver_override=False, curvature=0.0):
  return controller.update(curvature, model, speed, enabled, offset, authority, active, valid,
                           pause_on_signal, turn_signal_active, driver_override)


def _drive(controller, seconds, *, speed=_V_EGO, curvature=0.0, offset=0.0, authority=0.8,
           pause_on_signal=False, turn_signal_active=False, **model_kw):
  model = _model(k=curvature, **model_kw)
  n = int(round(seconds / DT_CTRL))
  out = [
    _update(controller, model, speed=speed, curvature=curvature, offset=offset, authority=authority,
            pause_on_signal=pause_on_signal, turn_signal_active=turn_signal_active) - curvature
    for _ in range(n)
  ]
  return np.asarray(out, dtype=float) * speed ** 2  # lateral accel correction (m/s^2)


@pytest.mark.parametrize(
  "kwargs",
  [
    {"enabled": False},
    {"active": False},
    {"valid": False},
    {"driver_override": True},
    {"speed": 4.0},  # < _MIN_V_EGO (30 km/h)
  ],
)
def test_hard_gates_are_noop(kwargs):
  assert _update(LaneCenteringController(), _model(center=0.3), **kwargs) == 0.0


def test_min_v_ego_is_30kph():
  just_below = 30.0 / 3.6 - 0.05
  just_above = 30.0 / 3.6 + 0.05
  assert _update(LaneCenteringController(), _model(center=0.3), speed=just_below) == 0.0
  push = _drive(LaneCenteringController(), 4.0, speed=just_above, center=0.3)
  assert push[-1] > 0.05


def test_fades_smoothly_below_min_speed():
  controller = LaneCenteringController()
  _drive(controller, 5.0, speed=15.0, center=0.5)
  start = controller.correction
  assert start > 0.0
  out = [
    _update(controller, _model(center=0.5), speed=5.0)
    for _ in range(500)
  ]
  assert controller.trust == 0.0
  assert 0.0 < out[0] < start
  assert abs(out[-1]) < 1e-6


def test_lane_change_resets_immediately():
  controller = LaneCenteringController()
  _drive(controller, 4.0, center=0.4)
  assert controller.correction > 0.0
  assert _update(controller, _model(center=0.4, lane_change=1)) == 0.0
  assert controller.correction == 0.0


def test_turn_signal_fades_lane_centering_correction():
  controller = LaneCenteringController()
  _drive(controller, 5.0, center=0.4, authority=0.0)
  before = controller.correction
  assert before > 0.0
  fading = _update(controller, _model(center=0.4), authority=0.0, pause_on_signal=True, turn_signal_active=True)
  assert 0.0 < fading < before

  for _ in range(400):
    fading = _update(controller, _model(center=0.4), authority=0.0, pause_on_signal=True, turn_signal_active=True)
  assert abs(fading) < 1e-6


def test_turn_signal_pause_can_be_disabled():
  controller = LaneCenteringController()
  _drive(controller, 5.0, center=0.4, authority=0.0)
  before = controller.correction
  signaled = _update(controller, _model(center=0.4), authority=0.0, pause_on_signal=False, turn_signal_active=True)
  assert signaled == pytest.approx(before, rel=1e-3)


@pytest.mark.parametrize(
  "field,value",
  [
    ("prob", np.nan),
    ("prob", 1.1),
    ("prob", -0.1),
    ("std", np.nan),
    ("std", -0.1),
  ],
)
def test_invalid_lane_confidence_is_rejected(field, value):
  model = _model(center=0.3)
  values = model.laneLineProbs if field == "prob" else model.laneLineStds
  values[1] = value
  assert _update(LaneCenteringController(), model) == 0.0


def test_input_must_cover_lookahead():
  model = _model(center=0.3)
  model.laneLines[1].x = model.laneLines[1].x[:6]
  model.laneLines[1].y = model.laneLines[1].y[:6]
  assert _update(LaneCenteringController(), model) == 0.0


def test_centered_adds_nothing():
  controller = LaneCenteringController()
  push = _drive(controller, 5.0, speed=30.0)
  assert controller.trust > 0.9
  assert np.abs(push).max() < 1e-3


def test_pulls_toward_lane_center_within_build_jerk():
  controller = LaneCenteringController()
  push = _drive(controller, 5.0, speed=30.0, center=0.5)
  assert push[-1] > 0.1
  assert controller.trust > 0.9
  assert np.all(np.diff(push) <= _BUILD_JERK * DT_CTRL + 1e-9)


def test_lane_center_error_steers_toward_center():
  right = _drive(LaneCenteringController(), 5.0, left=-1.5, right=2.1, authority=0.0)[-1]
  left = _drive(LaneCenteringController(), 5.0, left=-2.1, right=1.5, authority=0.0)[-1]
  assert right > 0.05
  assert left < -0.05


def test_flipping_sides_releases_fast_but_builds_slowly_past_zero():
  # 核心防高速左右晃動機制：回零可達 2.0 m/s³（防過衝），一旦跨零反轉強制降回 0.5 m/s³
  controller = LaneCenteringController()
  k = 0.0012  # ~1.08 m/s² at 30 m/s (108 km/h)
  _drive(controller, 5.0, speed=30.0, curvature=k, center=0.5)
  push = _drive(controller, 5.0, speed=30.0, curvature=k, center=-0.5)
  rate = np.diff(push) / DT_CTRL
  assert push[-1] < -0.1
  assert np.all(rate >= -_RELEASE_JERK - 1e-6)
  assert np.all(rate[push[:-1] <= 0.0] >= -_BUILD_JERK - 1e-6)
  crossing = push[1:][(push[:-1] > 0.0) & (push[1:] <= 0.0)]
  assert len(crossing) > 0 and np.all(crossing >= -_BUILD_JERK * DT_CTRL - 1e-9)


def test_weak_and_blurry_lines_scale_down_smoothly():
  clear = _drive(LaneCenteringController(), 5.0, center=0.5)[-1]
  faint = LaneCenteringController()
  faint_push = _drive(faint, 5.0, center=0.5, probs=(0.1, 0.1))
  assert faint.trust < 0.25 and abs(faint_push[-1]) < 0.25 * clear

  blurry = LaneCenteringController()
  blurry_push = _drive(blurry, 5.0, center=0.5, stds=(0.8, 0.8))
  assert blurry.trust == 0.0 and np.abs(blurry_push).max() < 1e-6


def test_lone_line_holds_through_blink_in_curve():
  controller = LaneCenteringController()
  v = 20.0
  k = 0.0025  # 1.0 m/s² curve
  _drive(controller, 6.0, speed=v, curvature=k, plan=0.3, probs=(0.9, 0.05))
  before = controller.trust
  _drive(controller, 0.25, speed=v, curvature=k, plan=0.3, probs=(0.1, 0.05), stds=(1.0, 0.1))
  bottom = controller.trust
  _drive(controller, 2.0, speed=v, curvature=k, plan=0.3, probs=(0.9, 0.05))
  assert before > 0.5
  assert bottom > 0.5 * before
  assert controller.trust > 0.85 * before


def test_wide_highway_split_reduces_trust():
  normal = LaneCenteringController()
  _drive(normal, 5.0, center=0.4, width=3.6)
  split = LaneCenteringController()
  _drive(split, 5.0, center=0.4, width=6.0)
  assert normal.trust > 0.9
  assert split.trust == 0.0


def test_offset_direction_and_narrow_lane_clamp():
  right = _drive(LaneCenteringController(), 5.0, offset=0.2, authority=0.0)[-1]
  left = _drive(LaneCenteringController(), 5.0, offset=-0.2, authority=0.0)[-1]
  assert right > 0.05
  assert left < -0.05

  at_limit = _drive(LaneCenteringController(), 5.0, left=-1.3, right=1.3, offset=0.2, authority=0.0)[-1]
  above_limit = _drive(LaneCenteringController(), 5.0, left=-1.3, right=1.3, offset=0.3, authority=0.0)[-1]
  assert np.isclose(at_limit, above_limit, rtol=1e-4)


def test_yields_when_model_goes_around_and_respects_e2e_authority():
  # authority = 1.0：完全讓出（同 sunnypilot Blendful）
  c_full = LaneCenteringController()
  _drive(c_full, 6.0, speed=30.0, authority=1.0)
  push_full = _drive(c_full, 3.0, speed=30.0, plan=0.8, authority=1.0)
  assert c_full.going_around
  assert c_full.trust < 0.05
  assert abs(push_full[-1]) < 0.02

  # authority = 0.8（預設 80%）：讓出 80%，保留至多 20% 信任度
  c_80 = LaneCenteringController()
  _drive(c_80, 6.0, speed=30.0, authority=0.8)
  _drive(c_80, 3.0, speed=30.0, plan=0.8, authority=0.8)
  assert c_80.going_around
  assert 0.15 < c_80.trust < 0.25

  # authority = 0.0：完全不讓出（純車道線置中）
  c_zero = LaneCenteringController()
  _drive(c_zero, 6.0, speed=30.0, authority=0.0)
  _drive(c_zero, 3.0, speed=30.0, plan=0.8, authority=0.0)
  assert c_zero.trust > 0.9


def test_uncertain_e2e_path_does_not_override():
  # 模型路徑不確定（path_std 過大）時，即使 plan 偏移也不讓出
  c_uncertain = LaneCenteringController()
  _drive(c_uncertain, 6.0, speed=30.0, authority=1.0, path_std=0.6)
  _drive(c_uncertain, 3.0, speed=30.0, plan=0.8, authority=1.0, path_std=0.6)
  assert c_uncertain.trust > 0.9

  # path_std 介於 0.25 與 0.35 之間：平滑部分讓出
  c_mid = LaneCenteringController()
  _drive(c_mid, 6.0, speed=30.0, authority=1.0, path_std=0.30)
  _drive(c_mid, 3.0, speed=30.0, plan=0.8, authority=1.0, path_std=0.30)
  assert 0.3 < c_mid.trust < 0.7


def test_e2e_speed_ramp_trusts_model_more_at_low_speed():
  # 低速（< 60 km/h）有效覆蓋上限向 100% 靠近；高速（>= 60 km/h）等於 UI authority
  c_low = LaneCenteringController()
  _drive(c_low, 6.0, speed=10.0, authority=0.5)
  _drive(c_low, 3.0, speed=10.0, plan=0.8, authority=0.5)

  c_high = LaneCenteringController()
  _drive(c_high, 6.0, speed=30.0, authority=0.5)
  _drive(c_high, 3.0, speed=30.0, plan=0.8, authority=0.5)

  assert c_low.trust < c_high.trust


def test_dk_does_not_grow_while_trust_falls():
  controller = LaneCenteringController()
  _drive(controller, 5.0, speed=25.0, center=0.3)
  for i in range(40):
    dk, trust = controller._dk, controller.trust
    p = max(0.05, 0.9 - 0.02 * i)
    _update(controller, _model(center=0.3, plan=-0.02 * i, probs=(p, p)), speed=25.0)
    if controller.trust < trust:
      assert abs(controller._dk) <= abs(dk) + 1e-12


def test_e2e_authority_scales_cruise_strength_monotonically():
  # 平常巡航時，百分比從 0% -> 50% -> 80% -> 100% 應單調平順地放柔置中力道，
  # 且 100% 仍保留 30% 輕度輔助（而非完全關掉）
  p0 = _drive(LaneCenteringController(), 6.0, speed=30.0, center=0.5, authority=0.0)[-1]
  p50 = _drive(LaneCenteringController(), 6.0, speed=30.0, center=0.5, authority=0.5)[-1]
  p80 = _drive(LaneCenteringController(), 6.0, speed=30.0, center=0.5, authority=0.8)[-1]
  p100 = _drive(LaneCenteringController(), 6.0, speed=30.0, center=0.5, authority=1.0)[-1]
  assert p0 > p50 > p80 > p100 > 0.05
  assert p50 / p0 == pytest.approx(0.65, rel=0.02)
  assert p80 / p0 == pytest.approx(0.44, rel=0.02)
  assert p100 / p0 == pytest.approx(0.30, rel=0.02)


def test_cruise_strength_is_immune_to_path_std_jitter():
  # 正常巡航時，path_std 在 0.20~0.40 間波動不應造成置中力道跳動（防高速晃動）
  low_std = _drive(LaneCenteringController(), 6.0, speed=30.0, center=0.4, authority=0.8, path_std=0.20)[-1]
  high_std = _drive(LaneCenteringController(), 6.0, speed=30.0, center=0.4, authority=0.8, path_std=0.40)[-1]
  assert low_std == pytest.approx(high_std, rel=1e-4)



# 【Claude 審查修正】新 modelV2 才重算目標：有 frameId 時同一張模型只算一次，
# 濾波 dt 改用兩次計算之間實際時間，結果與每幀重算等價。
def _with_frame(model, frame_id):
  model.frameId = frame_id
  return model


def test_target_computed_once_per_model_frame():
  c = LaneCenteringController()
  calls = []
  orig = c._compute_target

  def counting(*args, **kwargs):
    calls.append(1)
    return orig(*args, **kwargs)

  c._compute_target = counting
  for frame in range(20):
    model = _with_frame(_model(center=0.4), frame)
    for _ in range(5):  # 100Hz controlsd，同一張 20Hz modelV2 用 5 幀
      _update(c, model)
  assert len(calls) == 20


def test_frame_cache_matches_per_tick_compute():
  per_tick = LaneCenteringController()
  cached = LaneCenteringController()
  out_a, out_b = [], []
  for frame in range(int(6.0 / 0.05)):
    center = 0.4 * np.sin(frame * 0.05 * 0.5)
    model_a = _model(center=center)  # 沒有 frameId → 每幀重算（4487a3c 行為）
    model_b = _with_frame(_model(center=center), frame)
    for _ in range(5):
      out_a.append(_update(per_tick, model_a))
      out_b.append(_update(cached, model_b))
  out_a = np.asarray(out_a) * _V_EGO ** 2
  out_b = np.asarray(out_b) * _V_EGO ** 2
  assert np.max(np.abs(out_a)) > 0.05
  assert np.max(np.abs(out_a - out_b)) < 0.02  # m/s^2


def test_frame_cache_recomputes_after_fade():
  c = LaneCenteringController()
  model = _with_frame(_model(center=0.4), 7)
  for _ in range(200):
    _update(c, model)
  _update(c, model, speed=4.0)  # 低速淡出會清掉追蹤狀態與快取
  assert c._cached_target is None
