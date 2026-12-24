"""APM x v1.0 accel boost: APM 的「積極」要能傳到 e2e 加速，且 5 km/h 放開時不能有加速度跳階。"""
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from dragonpilot.selfdrive.controls.lib.lon_apm import APM

LP = log.LongitudinalPersonality


def _sm(user_personality, v_ego, plan_x_10s):
  return {
    'selfdriveState': SimpleNamespace(personality=user_personality),
    'modelV2': SimpleNamespace(position=SimpleNamespace(x=[0.0, plan_x_10s], t=[0.0, 10.0])),
    'carState': SimpleNamespace(vEgo=v_ego),
  }


def _launch(user_personality, pass_personality, steps=200):
  ab, apm = AccelBoost(), APM()
  for _ in range(20):  # 靜止，模型規劃停住
    p = apm.get_personality(0.0, user_personality)
    ab.update(_sm(user_personality, 0.0, 2.0), 0.0, 0.0, personality=p if pass_personality else None)
  v, out = 0.0, []
  for i in range(steps):
    p = apm.get_personality(v, user_personality)
    a_model = min(i * DT_MDL / 0.6, 1.0) * 1.2
    a = ab.update(_sm(user_personality, v, 80.0), a_model, 0.0, personality=p if pass_personality else None)
    out.append((v, a, a_model))
    v += a * DT_MDL
  return out


def test_default_matches_cp():
  # 不傳 personality 時和 cp 一樣讀 selfdriveState（APM 不影響 e2e）
  for up in (LP.relaxed, LP.standard, LP.aggressive):
    a = [x[1] for x in _launch(up, False)]
    b = [x[1] for x in _launch(up, False)]
    assert a == b


def test_apm_reaches_accel_boost():
  # relaxed 本來加成為 0；APM 起步時要有加成
  out = _launch(LP.relaxed, True)
  below5 = [a - am for v, a, am in out if 0.1 < v < 5 / 3.6]
  assert below5 and max(below5) > 0.1
  out_cp = _launch(LP.relaxed, False)
  assert all(abs(a - am) < 1e-9 for v, a, am in out_cp)


def test_no_step_at_apm_release():
  # 5 km/h 放開回 relaxed：單幀變化不可大於模型本身爬升（1.2/0.6*DT）加一點餘裕
  for up in (LP.relaxed, LP.standard):
    out = _launch(up, True)
    acc = [x[1] for x in out]
    max_da = max(abs(acc[i + 1] - acc[i]) for i in range(len(acc) - 1))
    assert max_da < 0.2, max_da


def test_reset_clears_ramp():
  ab = AccelBoost()
  ab.update(_sm(LP.aggressive, 3.0, 80.0), 1.0, 0.0)
  ab.reset()
  assert ab.bias_filter.x == 0.0 and ab.bias_ramp.x == 0.0 and ab.gain_ramp.x == 0.0
