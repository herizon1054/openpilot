import types

import numpy as np

from dragonpilot.selfdrive.controls.lib.lon_lbm import LBM


def sm(brake_prob=0.0, hard_brake=False, v_ego=50 / 3.6, have_probs=True, big=False):
  probs = [brake_prob] * 5 if have_probs else []
  return {
    'carState': types.SimpleNamespace(vEgo=v_ego),
    'modelV2': types.SimpleNamespace(big=big, meta=types.SimpleNamespace(
      hardBrakePredicted=hard_brake,
      disengagePredictions=types.SimpleNamespace(brakePressProbs=probs, brakeDisengageProbs=[0.0] * 5))),
  }


def lbm_after(**kwargs):
  lbm = LBM()
  for _ in range(200):  # let the filter settle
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
  lbm = lbm_after(brake_prob=0.3)
  assert abs(lbm.blend_ratio - 0.5) < 0.01
  assert abs(lbm.get_blend(20.0, 1.0, -1.0)) < 0.02


def test_hard_brake_forces_e2e():
  assert lbm_after(brake_prob=0.0, hard_brake=True).blend_ratio > 0.99


def test_low_speed_forces_e2e():
  assert lbm_after(brake_prob=0.0, v_ego=3.0).blend_ratio > 0.99


def test_missing_probs_defaults_cruise():
  assert lbm_after(have_probs=False).blend_ratio < 0.01


def test_low_speed_threshold():
  # 20 km/h 以下純 e2e，以上依煞車機率
  assert lbm_after(brake_prob=0.0, v_ego=19 / 3.6).blend_ratio > 0.99
  assert lbm_after(brake_prob=0.0, v_ego=21 / 3.6).blend_ratio < 0.01


def test_filter_time_constant():
  # 0.25 s 一階濾波：0.25 s 後約 60%
  lbm = lbm_after(brake_prob=0.0)
  for _ in range(5):
    lbm.update(sm(brake_prob=0.8))
  assert 0.55 < lbm.blend_ratio < 0.68


def test_osm_e2e_immediate_and_not_diluted():
  lbm = lbm_after(brake_prob=0.0)
  lbm.update(sm(brake_prob=0.0), osm_e2e=True)
  assert lbm.blend_ratio == 1.0
  assert lbm.get_blend(20.0, 0.0, -1.5) == -1.5


def test_osm_e2e_release_jumps_back():
  # 指令結束當幀跳回模型算的比例（同 Candy LongBlend）
  lbm = lbm_after(brake_prob=0.3)
  for _ in range(50):
    lbm.update(sm(brake_prob=0.3), osm_e2e=True)
    assert lbm.blend_ratio == 1.0
  lbm.update(sm(brake_prob=0.3))
  assert abs(lbm.blend_ratio - 0.5) < 0.01


def test_traffic_stop_release_is_filtered():
  # 紅綠燈停等：當幀純 e2e，結束後經濾波降回，不是當幀跳回
  lbm = lbm_after(brake_prob=0.0)
  lbm.update(sm(brake_prob=0.0), force_e2e=True)
  assert lbm.blend_ratio == 1.0
  lbm.update(sm(brake_prob=0.0))
  assert 0.8 < lbm.blend_ratio < 1.0
  for _ in range(200):
    lbm.update(sm(brake_prob=0.0))
  assert lbm.blend_ratio < 0.01


def test_red_light_decel_between_20_and_30_uses_e2e():
  # 實車 rlog 紅燈煞停：press 約 0.75、disengage 約 0.08。減速經過 20~30 km/h 時 e2e 減速不能被稀釋
  lbm = LBM()
  for kph in np.linspace(40, 21, 120):
    lbm.update(sm(brake_prob=0.75, v_ego=kph / 3.6))
  assert lbm.blend_ratio > 0.99


def test_threshold_same_at_all_speeds():
  # 20 km/h 以上各車速都是 0.2~0.4
  for kph in (30, 60, 100):
    for prob, expected in ((0.2, 0.0), (0.3, 0.5), (0.4, 1.0)):
      assert abs(lbm_after(brake_prob=prob, v_ego=kph / 3.6).blend_ratio - expected) < 0.01, (kph, prob)


def test_high_speed_hard_brake_still_e2e():
  assert lbm_after(brake_prob=0.1, hard_brake=True, v_ego=100 / 3.6).blend_ratio > 0.99


def test_big_model_low_speed_hysteresis():
  # eGPU 大模型：70 km/h 以下開、80 km/h 以上關，中間維持
  lbm = LBM()

  def settle(kph, big=True):
    for _ in range(200):
      lbm.update(sm(brake_prob=0.0, v_ego=kph / 3.6, big=big))
    return round(lbm.blend_ratio, 2)

  assert settle(75) == 0.0   # 從沒低於 70，不開
  assert settle(69) == 1.0
  assert settle(79) == 1.0
  assert settle(81) == 0.0
  assert settle(71) == 0.0
  assert settle(69) == 1.0


def test_big_model_lost_falls_back_after_20_frames():
  lbm = LBM()

  def step(big, n):
    for _ in range(n):
      lbm.update(sm(brake_prob=0.0, big=big))
    return lbm.blend_ratio

  assert step(True, 200) > 0.99
  assert step(False, 19) > 0.99   # 還在緩衝內
  assert step(True, 1) > 0.99     # 大模型回來，重新計數
  assert step(False, 19) > 0.99
  assert 0.8 < step(False, 1) < 0.99   # 第 20 幀退回，經濾波降回，不是當幀跳掉
  assert step(False, 200) < 0.01


def test_small_model_unchanged():
  assert lbm_after(brake_prob=0.0, v_ego=69 / 3.6).blend_ratio < 0.01


def test_big_model_brake_prob_threshold():
  # 80 km/h 以上：大模型 0.15~0.3，小模型維持 0.2~0.4
  for prob, small, big in ((0.12, 0.0, 0.0), (0.15, 0.0, 0.0), (0.225, 0.125, 0.5), (0.3, 0.5, 1.0), (0.4, 1.0, 1.0)):
    assert abs(lbm_after(brake_prob=prob, v_ego=90 / 3.6).blend_ratio - small) < 0.01, prob
    assert abs(lbm_after(brake_prob=prob, v_ego=90 / 3.6, big=True).blend_ratio - big) < 0.01, prob


def test_big_model_threshold_falls_back_after_20_frames():
  lbm = lbm_after(brake_prob=0.3, v_ego=90 / 3.6, big=True)
  for _ in range(19):
    lbm.update(sm(brake_prob=0.3, v_ego=90 / 3.6))
  assert lbm.blend_ratio > 0.99
  for _ in range(200):
    lbm.update(sm(brake_prob=0.3, v_ego=90 / 3.6))
  assert abs(lbm.blend_ratio - 0.5) < 0.01
