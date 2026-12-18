#!/usr/bin/env python3
"""radard_ext 基本測試：measured 全視為真實、EMA 提早鎖定、雷達救援、切入預測。

注意：import radard_ext 會 monkey patch radard.Track / radard.get_lead，
本測試檔單獨執行時無礙；與其他 radard 測試同 process 執行時需留意順序。
"""
from types import SimpleNamespace

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls import radard
from openpilot.selfdrive.controls.radard import KalmanParams, RADAR_TO_CAMERA
from dragonpilot.selfdrive.controls.radard_ext import (
  TrackDP, RadarDExt, get_lead_ext, RADAR_RESCUE_CONFIRM_FRAMES,
)


def make_track(identifier=1, d_rel=30.0, y_rel=0.0, v_rel=0.0, v_ego=20.0):
  track = TrackDP(identifier, v_ego + v_rel, KalmanParams(DT_MDL))
  track.update(d_rel, y_rel, v_rel, v_ego + v_rel)
  return track


def make_lead_msg(d_rel=30.0, y_rel=0.0, v_lead=20.0, prob=0.9):
  # leadsV3 欄位替身：x 由攝影機起算、y 向右為正（與 radar 座標相反）
  return SimpleNamespace(
    x=[d_rel + RADAR_TO_CAMERA], y=[-y_rel], v=[v_lead], a=[0.0],
    xStd=[1.0], yStd=[1.0], vStd=[1.0], prob=prob,
  )


def test_measured_always_true():
  # dp: 取消真實量測點判定，入口強制所有量測點視為真實
  track = make_track()
  track.update(30.0, 0.0, 0.0, 20.0, measured=False)
  assert track.measured is True


def test_monkey_patch_installed():
  assert radard.Track is TrackDP
  assert radard.get_lead is get_lead_ext
  assert issubclass(RadarDExt, radard.RadarD)


def test_ema_confidence_rises_on_match():
  v_ego = 20.0
  track = make_track(d_rel=30.0, y_rel=0.0, v_rel=0.0, v_ego=v_ego)
  lead_msg = make_lead_msg(d_rel=30.0, y_rel=0.0, v_lead=v_ego)
  before = track.ema_confidence[0]
  for _ in range(10):
    track.process_track_logic(0, lead_msg, v_ego, 0.9, is_turning=False, path_y=0.0)
  assert track.ema_confidence[0] > before
  assert not track.is_out_of_lane[0]


def test_ema_accumulates_while_turning():
  # measured 全放行：轉彎時也不再因非實測點被判 invalid
  v_ego = 20.0
  track = make_track(d_rel=30.0, y_rel=0.0, v_rel=0.0, v_ego=v_ego)
  lead_msg = make_lead_msg(d_rel=30.0, y_rel=0.0, v_lead=v_ego)
  before = track.ema_confidence[0]
  for _ in range(10):
    track.process_track_logic(0, lead_msg, v_ego, 0.9, is_turning=True, path_y=0.0)
  assert track.ema_confidence[0] > before


def test_radar_rescue_frames_accumulate_and_reset():
  v_ego = 20.0
  track = make_track(d_rel=40.0, y_rel=0.0, v_rel=-2.0, v_ego=v_ego)
  for _ in range(RADAR_RESCUE_CONFIRM_FRAMES):
    track.update_radar_rescue(v_ego, path_valid=True, path_y=0.0, steering_angle_deg=0.0)
  assert track.radar_rescue_frames >= RADAR_RESCUE_CONFIRM_FRAMES
  # 移出走廊後歸零
  track.update(40.0, 3.0, -2.0, v_ego - 2.0)
  track.update_radar_rescue(v_ego, path_valid=True, path_y=0.0, steering_angle_deg=0.0)
  assert track.radar_rescue_frames == 0


def test_cutin_frames_accumulate():
  v_ego = 20.0
  track = make_track(d_rel=15.0, y_rel=1.55, v_rel=-2.0, v_ego=v_ego)
  # 目標以約 0.8 m/s 朝本車路徑橫移（每幀 -0.04 m），應累積切入候選幀數
  y = 1.55
  for _ in range(12):
    track.update(15.0, y, -2.0, v_ego - 2.0)
    track.update_cutin(v_ego, path_valid=True, path_y=0.0, gated=False)
    y -= 0.04
  assert track.cutin_frames > 0
  assert track.cutin_measured_age == 0


def test_get_lead_ext_present_key():
  # v1.0 LeadData 用 present（非 status）；無前車時回 {'present': False}
  lead_msg = make_lead_msg(prob=0.0)
  lead_dict = get_lead_ext(20.0, True, {}, lead_msg, 20.0, 0.0, low_speed_override=False)
  assert lead_dict == {'present': False}


if __name__ == "__main__":
  test_measured_always_true()
  test_monkey_patch_installed()
  test_ema_confidence_rises_on_match()
  test_ema_accumulates_while_turning()
  test_radar_rescue_frames_accumulate_and_reset()
  test_cutin_frames_accumulate()
  test_get_lead_ext_present_key()
  print("test_radard_ext: all passed")
