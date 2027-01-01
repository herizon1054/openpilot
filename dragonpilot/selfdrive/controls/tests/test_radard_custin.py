"""radard_custin：只有 Custin 自己的雷達會啟用，以及各項前車選擇機制。"""
import subprocess
import sys
from types import SimpleNamespace

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls import radard
from openpilot.selfdrive.controls.radard import KalmanParams, RADAR_TO_CAMERA, RadarD, Track, dp_use_radard_custin
from dragonpilot.selfdrive.controls.radard_custin import (
  LeadHold, RadarDCustin, lane_mismatch, match_vision_to_track_custin,
)

CUSTIN = "HYUNDAI_CUSTIN_1ST_GEN"
RADAR, ESCC, MANDO = (1, 0x238), (0, 0x2AB), (1, 0x500)


def get_cp(candidate, *msgs):
  fingerprint = gen_empty_fingerprint()
  for bus, addr in msgs:
    fingerprint[bus][addr] = 8
  return interfaces[candidate].get_params(candidate, fingerprint, [], alpha_long=True, is_release=False, docs=False)


def make_track(d_rel, y_rel=0., v_rel=0., v_ego=20., identifier=1, cnt=5):
  track = Track(identifier, v_ego + v_rel, KalmanParams(DT_MDL))
  for _ in range(cnt):
    track.update(d_rel, y_rel, v_rel, v_ego + v_rel)
  return track


def make_lead(d_rel, y_rel=0., v_lead=20., prob=0.95):
  return SimpleNamespace(x=[d_rel + RADAR_TO_CAMERA], y=[-y_rel], v=[v_lead], a=[0.], xStd=[3.], yStd=[.5], vStd=[1.], prob=prob)


def test_enabled_for_custin_radar_only():
  assert dp_use_radard_custin(get_cp(CUSTIN, RADAR))
  assert dp_use_radard_custin(get_cp(CUSTIN, RADAR, ESCC))
  assert not dp_use_radard_custin(get_cp(CUSTIN, ESCC))            # 只有 ESCC 單一前車：原廠
  assert not dp_use_radard_custin(get_cp(CUSTIN, RADAR), ext_radar=True)
  for candidate in interfaces:
    if candidate not in (CUSTIN, "HYUNDAI_ELANTRA_2021", "HYUNDAI_ELANTRA_HEV_2021"):  # 伊蘭特同一種雷達
      assert not dp_use_radard_custin(get_cp(candidate, RADAR, ESCC, MANDO)), candidate


def test_stock_radard_untouched():
  # 不 monkey patch，也不會被其他車型連帶 import
  assert radard.RadarD is RadarD and RadarDCustin.update is not RadarD.update
  code = "import sys, openpilot.selfdrive.controls.radard; assert not any('custin' in m for m in sys.modules)"
  subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": ":".join(p for p in sys.path if p)})


def test_range_gate():
  # 速度與橫向都對不上時，距離要在 7% / 2 m 內（原廠 25% / 5 m）
  lead = make_lead(80., v_lead=20.)
  assert match_vision_to_track_custin(20., lead, {1: make_track(77., v_rel=-4.)}) is not None
  far = {1: make_track(65., v_rel=-4.)}
  assert match_vision_to_track_custin(20., lead, far) is None
  assert radard.match_vision_to_track(20., lead, far) is not None


def test_same_object_needs_headway():
  # 同速、同橫向即視為同一台，但 60 km/h 時 7 m 的「前車」不可能是視覺看到的 50 m 那台
  assert match_vision_to_track_custin(16.7, make_lead(50., v_lead=16.7), {1: make_track(35., v_ego=16.7)}) is not None
  assert match_vision_to_track_custin(16.7, make_lead(50., v_lead=16.7), {1: make_track(7., v_ego=16.7)}) is None


def test_stopped_object_nearer_than_stopped_lead():
  tracks = {1: make_track(9., y_rel=1.5, v_rel=-5., v_ego=5.)}
  assert match_vision_to_track_custin(5., make_lead(35., v_lead=0.), tracks) is None


def test_preferred_track_gets_a_second_look():
  lead, tracks = make_lead(50., v_lead=20.), {1: make_track(45., v_rel=-2.)}
  assert match_vision_to_track_custin(20., lead, tracks) is None
  assert match_vision_to_track_custin(20., lead, tracks, preferred_track_id=1) is tracks[1]


def test_lead_hold():
  hold = LeadHold()
  lead = make_track(20., v_rel=-2.).get_RadarState(0.9)
  hold.update(lead, 0.9, 10.)
  held = hold.update({'present': False}, 0.35, 10.)
  assert held['present'] and abs(held['dRel'] - (20. - 2. * DT_MDL)) < 1e-6
  assert not hold.update({'present': False}, 0.1, 10.)['present']  # 視覺確定沒有車
  # 停等時雷達掉線、視覺讀得更遠：沿用雷達最後的距離
  hold = LeadHold()
  hold.update(make_track(3.5, v_ego=0.).get_RadarState(0.9), 0.9, 0.)
  vision = radard.get_RadarState_from_vision(make_lead(9., v_lead=0.), 0., 0., 0.9)
  assert hold.update(vision, 0.9, 0.)['dRel'] == 3.5


def test_lane_mismatch():
  radar_lead = make_track(30., y_rel=-1.6, v_rel=0.).get_RadarState(0.95)
  assert lane_mismatch(radar_lead, make_lead(32., y_rel=0., v_lead=15.))
  assert not lane_mismatch(radar_lead, make_lead(32., y_rel=0., v_lead=20.))  # 視覺沒有比較慢
  assert not lane_mismatch({'present': False}, make_lead(32.))
