import types

from dragonpilot.selfdrive.controls.lib.lon_lbm import LBM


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


def test_opview_force_e2e():
  # opview 動態E2E模式-OSM判定要 E2E: 低煞車機率也要純 e2e
  lbm = LBM()
  for _ in range(200):
    lbm.update(sm(brake_prob=0.0), force_e2e=True)
  assert lbm.blend_ratio == 1.0
  # 交回後回到原本的比例
  for _ in range(200):
    lbm.update(sm(brake_prob=0.0), force_e2e=False)
  assert lbm.blend_ratio < 0.01


def test_opview_force_e2e_not_diluted():
  # 和 Candy0707 一樣不稀釋: 第一幀就是純 e2e
  lbm = lbm_after(brake_prob=0.0)
  assert lbm.blend_ratio < 0.01
  lbm.update(sm(brake_prob=0.0), force_e2e=True)
  assert lbm.blend_ratio == 1.0
  assert lbm.get_blend(20.0, 0.0, -1.5) == -1.5


def test_opview_release_is_filtered():
  # 刻意分歧: 指令結束後經 0.5 s 濾波降回, 不是當幀跳回
  lbm = LBM()
  for _ in range(5):
    lbm.update(sm(brake_prob=0.0), force_e2e=True)
  lbm.update(sm(brake_prob=0.0), force_e2e=False)
  assert 0.8 < lbm.blend_ratio < 1.0
