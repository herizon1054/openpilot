import types

from dragonpilot.selfdrive.controls.lib.lbm import LBM


def sm(brake_prob=0.0, hard_brake=False, v_ego=20.0, have_probs=True):
  probs = [brake_prob] * 5 if have_probs else []
  return {
    'carState': types.SimpleNamespace(vEgo=v_ego),
    'modelV2': types.SimpleNamespace(meta=types.SimpleNamespace(
      hardBrakePredicted=hard_brake,
      disengagePredictions=types.SimpleNamespace(brakeDisengageProbs=probs))),
  }


def lbm_after(**kwargs):
  lbm = LBM()
  for _ in range(200):  # let the 0.5s filter settle
    lbm.update(sm(**kwargs))
  return lbm


def test_low_brake_prob_pure_cruise():
  lbm = lbm_after(brake_prob=0.1)
  assert lbm.blend_ratio < 0.01
  assert abs(lbm.get_blend(20.0, 1.0, -1.0) - 1.0) < 0.02


def test_high_brake_prob_pure_e2e():
  lbm = lbm_after(brake_prob=0.8)
  assert lbm.blend_ratio > 0.99
  assert abs(lbm.get_blend(20.0, 1.0, -1.0) + 1.0) < 0.02


def test_mid_brake_prob_half_blend():
  lbm = lbm_after(brake_prob=0.4)
  assert abs(lbm.blend_ratio - 0.5) < 0.01
  assert abs(lbm.get_blend(20.0, 1.0, -1.0)) < 0.02


def test_hard_brake_forces_e2e():
  assert lbm_after(brake_prob=0.0, hard_brake=True).blend_ratio > 0.99


def test_low_speed_forces_e2e():
  assert lbm_after(brake_prob=0.0, v_ego=5.0).blend_ratio > 0.99


def test_missing_probs_defaults_cruise():
  assert lbm_after(have_probs=False).blend_ratio < 0.01
