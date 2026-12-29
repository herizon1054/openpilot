"""
test_gps_ins_fuser.py
=====================
gps_ins_fuser.py 的整合測試與離線 openpilot rlog / route 資料夾回放驗證工具。

支援兩種執行模式：
1. 內建合成場景測試（不需 rlog，直接驗證核心數學與所有功能）：
   python3 dragonpilot/selfdrive/gpsd/tests/test_gps_ins_fuser.py

   包含 7 項驗證場景：
   - test_01: WGS84 <-> ENU 座標精確來回轉換（次毫米級）
   - test_02: 輪速 liveOffset 線上自動學習（模擬車速灌水 +3.5%）與 Params JSON 持久化
   - test_03: 30 秒 GPS 完全斷訊續航（模擬長隧道／高架橋下含彎道與延遲補償）
   - test_04: 高架匝道爬升偵測（18 秒爬升 9.7m，同時注入橋下惡劣 GPS 高度跳點）
   - test_05: 停等紅燈 ZUPT/ZARU 零偏收斂 + 倒車檔位（reverse）反號保護
   - test_06: GPS 接收器延遲 liveLatency 線上自動學習（不寫死延遲，從 0.20s 自動收斂至 0.630s 與 0.095s 並持久化）
   - test_07: Route 資料夾與 realdata 平鋪萬用字元多段 segment 數字排序與 rlog/qlog 自動解析

2. 真實 openpilot 單檔 rlog、整個 route 資料夾，或 realdata 平鋪 segment（支援 * 展開）離線回放：
   python3 dragonpilot/selfdrive/gpsd/tests/test_gps_ins_fuser.py \
     --rlog /data/media/0/realdata/000000bc--43c0e52ee2* \
     --dropout 60:90 \
     --dropout 600:630 \
     --dropout 1200:1230 \
     --export-html params/track_map.html \
     --export-geojson params/track.geojson
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from dragonpilot.selfdrive.gpsd.gps_ins_fuser import (
  CameraOdometrySample,
  CarStateSample,
  DeviceMotionSample,
  GpsInsFuser,
  GpsMeasurement,
  LocalENUFrame,
  VehicleParamsSample,
  wrap_angle,
)


class _InMemoryParamsBackend:
  """合成單元測試專用的記憶體內 Params 模擬，避免覆寫車機真實 /data/params。"""

  def __init__(self) -> None:
    self._data: dict[str, str] = {}

  def get(self, key: str) -> str | None:
    return self._data.get(key)

  def put(self, key: str, value: str) -> None:
    self._data[key] = value

# 每個 segment 內搜尋 log 檔的優先順序（優先使用完整 rlog，沒有才退回 qlog）
LOG_CANDIDATE_NAMES = ("rlog.zst", "rlog.bz2", "rlog", "qlog.zst", "qlog.bz2", "qlog")


def _extract_segment_index(name: str) -> int | None:
  """從資料夾名稱萃取 segment 編號（支援 '0', '12', '00000046--fc30aeab19--12' 等格式）。"""
  if name.isdigit():
    return int(name)
  m = re.search(r"--(\d+)$", name)
  if m:
    return int(m.group(1))
  return None


def _pick_log_in_dir(seg_dir: Path) -> str | None:
  """在單一 segment 資料夾內依優先順序尋找可用的 rlog / qlog 檔案。"""
  for fname in LOG_CANDIDATE_NAMES:
    candidate = seg_dir / fname
    if candidate.is_file():
      return str(candidate)
  return None


def resolve_rlog_files(rlog_path: str | list[str], segment_slice: tuple[int, int] | None = None) -> list[str]:
  """
  解析 --rlog 路徑：
  - 若為單一檔案：直接回傳 [rlog_path]。
  - 若為單一 segment 資料夾（內含 rlog.zst 等）：回傳該檔。
  - 若為整個 route 資料夾（內含 0/, 1/, 2/, ... 或 *--0/, *--1/）：依數字順序串接所有 segment。
  - 若為多個路徑（例如 shell 展開的 realdata/<route>--*）或帶萬用字元字串：自動展開並依 segment 數值排序。
  """
  raw_paths = [rlog_path] if isinstance(rlog_path, str) else list(rlog_path)
  expanded: list[str] = []
  for item in raw_paths:
    if any(ch in item for ch in "*?["):
      matches = sorted(glob.glob(item))
      if not matches:
        raise FileNotFoundError(f"萬用字元路徑找不到任何符合項目：{item}")
      expanded.extend(matches)
    else:
      expanded.append(item)

  if not expanded:
    raise FileNotFoundError("未提供任何有效的 --rlog 路徑。")

  # 情況 0：多個路徑（例如 bash 展開 realdata/000000bc--43c0e52ee2* 成多個 segment 資料夾或檔案）
  if len(expanded) > 1:
    indexed_multi: list[tuple[int, str]] = []
    for item in expanded:
      p = Path(item)
      if p.is_file():
        seg_idx = _extract_segment_index(p.parent.name)
        indexed_multi.append((seg_idx if seg_idx is not None else len(indexed_multi), str(p)))
      elif p.is_dir():
        found = _pick_log_in_dir(p)
        if found is not None:
          seg_idx = _extract_segment_index(p.name)
          indexed_multi.append((seg_idx if seg_idx is not None else len(indexed_multi), found))

    if not indexed_multi:
      raise FileNotFoundError(f"在指定路徑清單中找不到任何 {LOG_CANDIDATE_NAMES} 檔案：{raw_paths}")

    indexed_multi.sort(key=lambda item: item[0])
    if segment_slice is not None:
      s_start, s_end = segment_slice
      indexed_multi = [(idx, fp) for idx, fp in indexed_multi if s_start <= idx <= s_end]
      if not indexed_multi:
        raise ValueError(f"在 --segments {s_start}:{s_end} 範圍內找不到任何 segment 檔案。")
    return [fp for _, fp in indexed_multi]

  # 單一路徑邏輯
  single_path = expanded[0]
  p = Path(single_path)
  if p.is_file():
    return [str(p)]
  if not p.is_dir():
    raise FileNotFoundError(f"找不到指定的檔案或資料夾：{single_path}")

  # 情況 1：資料夾本身直接放著 rlog.zst / qlog.zst
  direct = _pick_log_in_dir(p)
  if direct is not None:
    return [direct]

  # 情況 2：資料夾底下有多個數字命名的 segment 子資料夾（0/, 1/, ..., 10/ 或 *--0/, *--1/）
  indexed_files: list[tuple[int, str]] = []
  for entry in p.iterdir():
    if not entry.is_dir():
      continue
    seg_idx = _extract_segment_index(entry.name)
    if seg_idx is None:
      continue
    found = _pick_log_in_dir(entry)
    if found is not None:
      indexed_files.append((seg_idx, found))

  if not indexed_files:
    raise FileNotFoundError(
      f"資料夾 '{single_path}' 及其數字子資料夾內找不到任何 {LOG_CANDIDATE_NAMES} 檔案。"
    )

  # 嚴格依 segment 數值排序（避免字串排序把 10 排在 2 前面）
  indexed_files.sort(key=lambda item: item[0])

  if segment_slice is not None:
    s_start, s_end = segment_slice
    indexed_files = [(idx, fp) for idx, fp in indexed_files if s_start <= idx <= s_end]
    if not indexed_files:
      raise ValueError(f"在 --segments {s_start}:{s_end} 範圍內找不到任何 segment 檔案。")

  return [fp for _, fp in indexed_files]


def _parse_segment_slice(raw: str | None) -> tuple[int, int] | None:
  """解析 --segments START:END（含頭尾，例如 0:5 代表 segment 0 到 5）。"""
  if not raw:
    return None
  parts = raw.split(":")
  if len(parts) != 2:
    raise ValueError(f"無效的 --segments 格式 '{raw}'，應為 START:END（例如 0:5）")
  s, e = int(parts[0]), int(parts[1])
  if e < s:
    raise ValueError(f"--segments 結束編號不可小於起始編號：{raw}")
  return (s, e)


# ==============================================================================
# 第一部分：內建 7 項合成場景單元測試
# ==============================================================================
class TestGpsInsFuserSynthetic(unittest.TestCase):
  """以可控物理真值驗證 3D ENU ESKF、liveOffset、liveLatency、斷訊續航與高架爬升。"""

  # 測試基準點（高雄楠梓附近）
  BASE_LAT = 22.7280
  BASE_LON = 120.3060
  BASE_ALT = 15.0

  def test_01_wgs84_enu_roundtrip_accuracy(self) -> None:
    """驗證 WGS84 <-> ENU 精確橢球轉換來回誤差小於 0.1 毫米。"""
    frame = LocalENUFrame(self.BASE_LAT, self.BASE_LON, self.BASE_ALT)
    test_points = [
      np.array([0.0, 0.0, 0.0]),
      np.array([1234.567, -2345.678, 12.345]),
      np.array([-8500.0, 6200.0, 150.0]),
    ]
    for pt in test_points:
      lat, lon, alt = frame.enu_to_geodetic(pt)
      pt_back = frame.geodetic_to_enu(lat, lon, alt)
      err_m = float(np.linalg.norm(pt_back - pt))
      self.assertLess(err_m, 1e-4, f"ENU 來回轉換誤差過大: {err_m:.6f} m")

  def test_02_live_offset_learning_and_persistence(self) -> None:
    """
    模擬原廠車速表灌水 +3.5%（即真實車速 = 0.965 * v_wheel），
    在開闊直線高速公路行駛 120 秒後，驗證 liveOffset 自動收斂並能透過 Params 持久化讀取。
    """
    rng = np.random.default_rng(42)
    frame = LocalENUFrame(self.BASE_LAT, self.BASE_LON, self.BASE_ALT)
    true_scale = 0.965
    true_speed = 25.0  # 90 km/h
    dt = 0.05          # 20Hz

    if True:
      backend = _InMemoryParamsBackend()
      fuser = GpsInsFuser(params_backend=backend, vehicle_params=VehicleParamsSample())

      pos = np.array([0.0, 0.0, 0.0])
      heading = math.radians(30.0)
      gps_queue: list[tuple[float, GpsMeasurement]] = []
      latency = 0.095

      for step in range(int(120.0 / dt)):
        t = step * dt
        pos[0] += true_speed * math.sin(heading) * dt
        pos[1] += true_speed * math.cos(heading) * dt

        if step % 2 == 0:
          lat, lon, alt = frame.enu_to_geodetic(pos + np.array([rng.normal(0, 0.8), rng.normal(0, 0.8), rng.normal(0, 1.5)]))
          gps_msg = GpsMeasurement(
            t=t + latency,
            lat=lat, lon=lon, alt=alt,
            bearing_deg=math.degrees(heading) + float(rng.normal(0, 0.4)),
            speed=true_speed + float(rng.normal(0, 0.08)),
            horizontal_accuracy=1.5,
            vertical_accuracy=2.5,
            bearing_accuracy_deg=1.0,
            speed_accuracy=0.15,
            has_fix=True,
            source="gpsLocationExternal",
            latency=latency,
          )
          gps_queue.append((t + latency, gps_msg))

        while gps_queue and gps_queue[0][0] <= t:
          _, msg = gps_queue.pop(0)
          fuser.update_gps(msg)

        v_wheel = true_speed / true_scale
        dm = DeviceMotionSample(t=t, angular_velocity_device=(0.0, 0.0, float(rng.normal(0, 0.001))), orientation_ned=(0.0, 0.0, heading))
        car = CarStateSample(
          t=t, v_ego=v_wheel,
          wheel_speeds=(v_wheel, v_wheel, v_wheel, v_wheel),
          standstill=False, gear_shifter="drive", steering_angle_deg=0.0, a_ego=0.0,
        )
        fuser.predict(dm, car)

      fuser.save_live_params(force=True, current_t=120.0)
      st = fuser.get_state(120.0)
      self.assertGreater(st.live_offset_samples, 100)
      self.assertAlmostEqual(st.wheel_speed_scale, true_scale, delta=0.008)
      self.assertTrue(math.isfinite(st.position_error_m) and st.position_error_m >= 0.0)

      fuser_reloaded = GpsInsFuser(params_backend=backend)
      self.assertAlmostEqual(float(fuser_reloaded.x[7]), st.wheel_speed_scale, places=5)

  def test_03_gps_dropout_30s_curved_tunnel(self) -> None:
    """
    模擬先在開闊路段暖機 30 秒，接著進入 30 秒長隧道／高架橋下（GPS 完全斷訊，含平滑右轉彎），
    驗證斷訊期間慣導推算誤差控制在公尺級以內，且 GPS 恢復後平滑收斂。
    """
    rng = np.random.default_rng(7)
    frame = LocalENUFrame(self.BASE_LAT, self.BASE_LON, self.BASE_ALT)
    fuser = GpsInsFuser(vehicle_params=VehicleParamsSample(steer_ratio=15.0, wheelbase=2.7))

    dt = 0.05
    pos = np.array([0.0, 0.0, 0.0])
    heading = 0.0
    speed = 18.0
    true_bg_z = 0.003
    latency = 0.095
    gps_queue: list[tuple[float, GpsMeasurement]] = []
    dropout_errors: list[float] = []

    for step in range(int(75.0 / dt)):
      t = step * dt
      true_yaw_rate = math.radians(2.0) if (35.0 <= t < 50.0) else 0.0
      heading = wrap_angle(heading + true_yaw_rate * dt)
      pos[0] += speed * math.sin(heading) * dt
      pos[1] += speed * math.cos(heading) * dt

      in_dropout = (30.0 <= t < 60.0)

      if (step % 2 == 0) and not in_dropout:
        lat, lon, alt = frame.enu_to_geodetic(pos + np.array([rng.normal(0, 0.6), rng.normal(0, 0.6), 0.0]))
        gps_queue.append((t + latency, GpsMeasurement(
          t=t + latency, lat=lat, lon=lon, alt=alt,
          bearing_deg=math.degrees(heading) % 360.0,
          speed=speed, horizontal_accuracy=1.2, vertical_accuracy=2.0,
          bearing_accuracy_deg=1.0, speed_accuracy=0.1, has_fix=True,
          source="gpsLocationExternal", latency=latency,
        )))

      while gps_queue and gps_queue[0][0] <= t:
        _, msg = gps_queue.pop(0)
        if not in_dropout:
          fuser.update_gps(msg)

      dm = DeviceMotionSample(
        t=t,
        angular_velocity_device=(0.0, 0.0, true_yaw_rate + true_bg_z + float(rng.normal(0, 0.001))),
        orientation_ned=(0.0, 0.0, heading),
      )
      car = CarStateSample(
        t=t, v_ego=speed,
        wheel_speeds=(speed, speed, speed, speed),
        standstill=False, gear_shifter="drive",
      )
      fuser.predict(dm, car)

      if in_dropout:
        st = fuser.get_state(t)
        est_enu = frame.geodetic_to_enu(st.lat, st.lon, st.alt)
        dropout_errors.append(float(math.hypot(est_enu[0] - pos[0], est_enu[1] - pos[1])))

    max_err = max(dropout_errors)
    rmse_err = float(np.sqrt(np.mean(np.square(dropout_errors))))
    self.assertLess(rmse_err, 5.0, f"30 秒斷訊 RMSE 過大: {rmse_err:.2f} m")
    self.assertLess(max_err, 10.0, f"30 秒斷訊最大漂移過大: {max_err:.2f} m")

  def test_04_elevated_ramp_climb_and_bad_gps_alt_rejection(self) -> None:
    """
    模擬上高架匝道：前 10 秒平面行駛，10s~28s 以 4.5% 坡度爬升約 9.7 公尺，28s~30s 回到高架平面，
    期間即使 GPS 高度雜訊大（+/- 6m），仍能靠 3D Pitch + cameraOdometry 精準偵測爬升高度與坡度。
    """
    rng = np.random.default_rng(99)
    frame = LocalENUFrame(self.BASE_LAT, self.BASE_LON, self.BASE_ALT)
    fuser = GpsInsFuser()

    dt = 0.05
    pos = np.array([0.0, 0.0, 0.0])
    speed = 12.0
    ramp_pitch = math.atan(0.045)
    grade_on_ramp: float | None = None
    delta_alt_at_top: float | None = None

    for step in range(int(30.0 / dt)):
      t = step * dt
      in_ramp = (10.0 <= t < 28.0)
      pitch = ramp_pitch if in_ramp else 0.0
      pos[1] += speed * math.cos(pitch) * dt
      pos[2] += speed * math.sin(pitch) * dt

      if step % 4 == 0:
        lat, lon, alt = frame.enu_to_geodetic(pos + np.array([0.0, 0.0, float(rng.normal(0, 6.0))]))
        fuser.update_gps(GpsMeasurement(
          t=t, lat=lat, lon=lon, alt=alt, bearing_deg=0.0, speed=speed,
          horizontal_accuracy=2.0, vertical_accuracy=8.0,
          bearing_accuracy_deg=2.0, speed_accuracy=0.2, has_fix=True, latency=0.0,
        ))

      dm = DeviceMotionSample(t=t, angular_velocity_device=(0.0, 0.0, 0.0), orientation_ned=(0.0, pitch, 0.0))
      car = CarStateSample(t=t, v_ego=speed, wheel_speeds=(speed, speed, speed, speed))
      cam = CameraOdometrySample(t=t, v_forward=speed * math.cos(pitch), v_up=speed * math.sin(pitch))
      fuser.predict(dm, car, cam_odom=cam)

      if abs(t - 26.0) < 0.03:
        grade_on_ramp = fuser.get_state(t).road_grade_pct
      if abs(t - 27.9) < 0.03:
        delta_alt_at_top = fuser.get_state(t).delta_alt_15s_m

    st_flat_top = fuser.get_state(30.0)
    assert grade_on_ramp is not None and delta_alt_at_top is not None
    self.assertGreater(delta_alt_at_top, 6.0, f"未偵測到高架爬升: delta_alt_15s={delta_alt_at_top:.2f} m")
    self.assertGreater(grade_on_ramp, 3.5, f"匝道爬升坡度偏低: {grade_on_ramp:.2f}%")
    self.assertLess(abs(st_flat_top.road_grade_pct), 1.0)

  def test_05_standstill_zupt_and_reverse_gear(self) -> None:
    """驗證停紅燈 ZUPT/ZARU 零偏收斂與倒車檔位（reverse）反號保護。"""
    fuser = GpsInsFuser()
    fuser.update_gps(GpsMeasurement(
      t=0.0, lat=self.BASE_LAT, lon=self.BASE_LON, alt=self.BASE_ALT,
      bearing_deg=0.0, speed=10.0, horizontal_accuracy=1.0, vertical_accuracy=2.0,
      bearing_accuracy_deg=1.0, speed_accuracy=0.1, has_fix=True, latency=0.0,
    ))

    dt = 0.05
    for step in range(1, int(25.0 / dt) + 1):
      t = step * dt
      fuser.predict(
        DeviceMotionSample(t=t, angular_velocity_device=(0.0, 0.0, 0.02)),
        CarStateSample(t=t, v_ego=0.0, standstill=True, gear_shifter="drive"),
      )
    st_stop = fuser.get_state(25.0)
    self.assertLess(math.hypot(st_stop.enu_e, st_stop.enu_n), 0.05, "靜止時位置不應漂移")
    self.assertAlmostEqual(float(fuser.x[5]), 0.02, delta=0.002, msg="停紅燈期間應收斂陀螺儀零偏")

    for step in range(1, int(5.0 / dt) + 1):
      t = 25.0 + step * dt
      fuser.predict(
        DeviceMotionSample(t=t, angular_velocity_device=(0.0, 0.0, 0.02)),
        CarStateSample(t=t, v_ego=2.0, wheel_speeds=(2.0, 2.0, 2.0, 2.0), standstill=False, gear_shifter="reverse"),
      )
    st_rev = fuser.get_state(30.0)
    self.assertAlmostEqual(st_rev.enu_n, -10.0, delta=0.5, msg="倒車應朝正南(-N)移動約 10m")

  def test_06_live_latency_learning_and_persistence(self) -> None:
    """驗證不寫死接收器延遲時，系統能透過加減速與轉彎自動收斂至真實延遲並持久化。"""
    def _run_latency_scenario(true_latency: float, source_name: str, backend: _InMemoryParamsBackend) -> float:
      rng = np.random.default_rng(123 if source_name == "gpsLocation" else 456)
      frame = LocalENUFrame(self.BASE_LAT, self.BASE_LON, self.BASE_ALT)
      fuser = GpsInsFuser(params_backend=backend)
      dt = 0.05
      pos = np.array([0.0, 0.0, 0.0])
      heading = 0.0
      speed = 8.0
      gps_queue: list[tuple[float, GpsMeasurement]] = []

      for step in range(int(90.0 / dt)):
        t = step * dt
        accel = 1.6 * math.sin(2.0 * math.pi * t / 12.0)
        speed = float(np.clip(speed + accel * dt, 5.0, 22.0))
        yaw_rate = 0.14 * math.sin(2.0 * math.pi * t / 18.0)
        heading = wrap_angle(heading + yaw_rate * dt)
        pos[0] += speed * math.sin(heading) * dt
        pos[1] += speed * math.cos(heading) * dt

        if step % 4 == 0:
          lat, lon, alt = frame.enu_to_geodetic(pos + np.array([rng.normal(0, 0.7), rng.normal(0, 0.7), 0.0]))
          gps_queue.append((t + true_latency, GpsMeasurement(
            t=t + true_latency,
            lat=lat, lon=lon, alt=alt,
            bearing_deg=(math.degrees(heading) + float(rng.normal(0, 0.4))) % 360.0,
            speed=speed + float(rng.normal(0, 0.08)),
            horizontal_accuracy=1.5,
            vertical_accuracy=2.5,
            bearing_accuracy_deg=1.0,
            speed_accuracy=0.12,
            has_fix=True,
            source=source_name,
            latency=None,
          )))

        while gps_queue and gps_queue[0][0] <= t:
          _, msg = gps_queue.pop(0)
          fuser.update_gps(msg)

        dm = DeviceMotionSample(t=t, angular_velocity_device=(0.0, 0.0, yaw_rate), orientation_ned=(0.0, 0.0, heading))
        car = CarStateSample(
          t=t, v_ego=speed, wheel_speeds=(speed, speed, speed, speed),
          standstill=False, gear_shifter="drive", a_ego=accel,
        )
        fuser.predict(dm, car)

      fuser.save_live_params(force=True, current_t=90.0)
      st = fuser.get_state(90.0)
      self.assertGreater(st.live_latency_samples, 30)
      return st.gps_latency_sec

    backend = _InMemoryParamsBackend()

    learned_qcom = _run_latency_scenario(0.630, "gpsLocation", backend)
    self.assertAlmostEqual(learned_qcom, 0.630, delta=0.030, msg=f"gpsLocation 延遲收斂誤差過大: {learned_qcom:.3f}s")

    learned_ext = _run_latency_scenario(0.095, "gpsLocationExternal", backend)
    self.assertAlmostEqual(learned_ext, 0.095, delta=0.030, msg=f"gpsLocationExternal 延遲收斂誤差過大: {learned_ext:.3f}s")

    reloaded = GpsInsFuser(params_backend=backend)
    self.assertAlmostEqual(reloaded.get_latency_state("gpsLocation").latency_sec, learned_qcom, places=4)
    self.assertAlmostEqual(reloaded.get_latency_state("gpsLocationExternal").latency_sec, learned_ext, places=4)

  def test_07_resolve_route_directory_numeric_sort(self) -> None:
    """驗證 route 資料夾與 realdata 平鋪萬用字元皆能依 segment 數值正確排序（0, 1, 2, 10）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
      root = Path(tmpdir)
      for seg in ("10", "2", "0", "1"):
        seg_dir = root / seg
        seg_dir.mkdir()
        # 同時建立 qlog 與 rlog，驗證優先選取 rlog.zst
        (seg_dir / "qlog.zst").write_bytes(b"")
        if seg != "2":
          (seg_dir / "rlog.zst").write_bytes(b"")

      files = resolve_rlog_files(tmpdir)
      rel = [Path(p).relative_to(root).as_posix() for p in files]
      self.assertEqual(rel, ["0/rlog.zst", "1/rlog.zst", "2/qlog.zst", "10/rlog.zst"])

      sliced = resolve_rlog_files(tmpdir, segment_slice=(1, 2))
      rel_sliced = [Path(p).relative_to(root).as_posix() for p in sliced]
      self.assertEqual(rel_sliced, ["1/rlog.zst", "2/qlog.zst"])

    # 驗證 realdata 平鋪格式（多個路徑清單與萬用字元字串）
    with tempfile.TemporaryDirectory() as tmpdir:
      root = Path(tmpdir)
      route_prefix = "000000bc--43c0e52ee2"
      seg_dirs: list[str] = []
      for seg in ("10", "2", "0", "1"):
        seg_dir = root / f"{route_prefix}--{seg}"
        seg_dir.mkdir()
        (seg_dir / "rlog.zst").write_bytes(b"")
        seg_dirs.append(str(seg_dir))

      files_from_list = resolve_rlog_files(seg_dirs)
      rel_list = [Path(p).relative_to(root).as_posix() for p in files_from_list]
      self.assertEqual(
        rel_list,
        [f"{route_prefix}--0/rlog.zst", f"{route_prefix}--1/rlog.zst", f"{route_prefix}--2/rlog.zst", f"{route_prefix}--10/rlog.zst"],
      )

      files_from_glob = resolve_rlog_files(str(root / f"{route_prefix}*"), segment_slice=(1, 2))
      rel_glob = [Path(p).relative_to(root).as_posix() for p in files_from_glob]
      self.assertEqual(rel_glob, [f"{route_prefix}--1/rlog.zst", f"{route_prefix}--2/rlog.zst"])


# ==============================================================================
# 第二部分：真實 openpilot 單檔 rlog 或整個 route 資料夾離線回放與斷訊壓力測試
# ==============================================================================
def _parse_dropout_windows(raw_windows: list[str]) -> list[tuple[float, float]]:
  """解析命令列 --dropout START:END 參數（相對於 route 起始秒數）。"""
  windows: list[tuple[float, float]] = []
  for item in raw_windows:
    parts = item.split(":")
    if len(parts) != 2:
      raise ValueError(f"無效的 dropout 格式 '{item}'，應為 START:END（例如 60:90）")
    s, e = float(parts[0]), float(parts[1])
    if e <= s:
      raise ValueError(f"dropout 結束時間必須大於開始時間: {item}")
    windows.append((s, e))
  return windows


def _export_geojson(filepath: str, fused_pts: list[dict[str, Any]], raw_gps_pts: list[dict[str, Any]]) -> None:
  """匯出 GeoJSON 軌跡檔（可用 QGIS / geojson.io 疊圖比對並行路與高架路段）。"""
  features: list[dict[str, Any]] = []
  if len(fused_pts) >= 2:
    features.append({
      "type": "Feature",
      "properties": {"name": "GPS-INS Fused 3D Track", "stroke": "#1a73e8", "stroke-width": 4},
      "geometry": {
        "type": "LineString",
        "coordinates": [[p["lon"], p["lat"], round(p["alt"], 2)] for p in fused_pts],
      },
    })
  if len(raw_gps_pts) >= 2:
    features.append({
      "type": "Feature",
      "properties": {"name": "Raw GPS Track", "stroke": "#ea4335", "stroke-width": 2},
      "geometry": {
        "type": "LineString",
        "coordinates": [[p["lon"], p["lat"], round(p["alt"], 2)] for p in raw_gps_pts],
      },
    })
  out = Path(filepath)
  out.parent.mkdir(parents=True, exist_ok=True)
  with out.open("w", encoding="utf-8") as f:
    json.dump({"type": "FeatureCollection", "features": features}, f, ensure_ascii=False, indent=2)


def _export_html_map(
  filepath: str,
  fused_pts: list[dict[str, Any]],
  raw_gps_pts: list[dict[str, Any]],
  dropout_gt_pts: list[dict[str, Any]],
) -> None:
  """匯出獨立互動式 Leaflet HTML 地圖，方便在瀏覽器直接比對並行路、高架爬升與斷訊飄移。"""
  center = [fused_pts[0]["lat"], fused_pts[0]["lon"]] if fused_pts else [22.728, 120.306]
  fused_coords = [[round(p["lat"], 7), round(p["lon"], 7)] for p in fused_pts]
  raw_coords = [[round(p["lat"], 7), round(p["lon"], 7)] for p in raw_gps_pts]
  gt_coords = [[round(p["lat"], 7), round(p["lon"], 7)] for p in dropout_gt_pts]
  ramp_coords = [[round(p["lat"], 7), round(p["lon"], 7)] for p in fused_pts if abs(p.get("delta_alt_15s", 0.0)) >= 4.0]

  html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <title>GPS-INS 離線 Route 回放比對地圖</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <style>
    html, body, #map {{ height: 100%; margin: 0; font-family: sans-serif; }}
    .legend {{
      position: fixed; bottom: 20px; left: 20px; z-index: 999;
      background: rgba(255,255,255,0.92); padding: 10px 14px; border-radius: 8px;
      box-shadow: 0 2px 8px rgba(0,0,0,0.2); font-size: 13px; line-height: 1.6;
    }}
  </style>
</head>
<body>
  <div id="map"></div>
  <div class="legend">
    <div><span style="color:#1a73e8;font-weight:bold;">━━</span> 新 3D GPS-INS 融合軌跡</div>
    <div><span style="color:#888888;font-weight:bold;">━━</span> 原始 GPS 軌跡</div>
    <div><span style="color:#d93025;font-weight:bold;">━━</span> 斷訊壓力測試區間（被遮蔽之真實 GPS）</div>
    <div><span style="color:#f9ab00;font-weight:bold;">●</span> 高架匝道爬升／下降偵測點（|ΔU 15s| ≥ 4m）</div>
  </div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script>
    const map = L.map('map').setView({json.dumps(center)}, 16);
    const googleRoad = L.tileLayer('https://mt1.google.com/vt/lyrs=m&x={{x}}&y={{y}}&z={{z}}', {{
      maxZoom: 21, attribution: '&copy; Google Maps'
    }}).addTo(map);
    const googleHybrid = L.tileLayer('https://mt1.google.com/vt/lyrs=y&x={{x}}&y={{y}}&z={{z}}', {{
      maxZoom: 21, attribution: '&copy; Google Maps'
    }});
    const nlscEmap = L.tileLayer('https://wmts.nlsc.gov.tw/wmts/EMAP/default/GoogleMapsCompatible/{{z}}/{{y}}/{{x}}', {{
      maxZoom: 19, attribution: '&copy; 內政部國土測繪中心 NLSC'
    }});
    const esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      maxZoom: 19, attribution: 'Tiles &copy; Esri'
    }});
    L.control.layers({{
      'Google 街道圖（預設）': googleRoad,
      'Google 衛星混合圖': googleHybrid,
      '台灣國土測繪地圖 (NLSC)': nlscEmap,
      'Esri 衛星影像': esriSat
    }}).addTo(map);
    const rawCoords = {json.dumps(raw_coords)};
    const fusedCoords = {json.dumps(fused_coords)};
    const gtCoords = {json.dumps(gt_coords)};
    const rampCoords = {json.dumps(ramp_coords)};

    if (rawCoords.length) L.polyline(rawCoords, {{color: '#888888', weight: 2, opacity: 0.7}}).addTo(map);
    if (fusedCoords.length) {{
      const line = L.polyline(fusedCoords, {{color: '#1a73e8', weight: 4, opacity: 0.9}}).addTo(map);
      map.fitBounds(line.getBounds());
    }}
    if (gtCoords.length) L.polyline(gtCoords, {{color: '#d93025', weight: 3, dashArray: '6,6'}}).addTo(map);
    for (let i = 0; i < rampCoords.length; i += 5) {{
      L.circleMarker(rampCoords[i], {{radius: 4, color: '#f9ab00', fillOpacity: 0.85}}).addTo(map);
    }}
  </script>
</body>
</html>
"""
  out = Path(filepath)
  out.parent.mkdir(parents=True, exist_ok=True)
  with out.open("w", encoding="utf-8") as f:
    f.write(html)


def _interp_fused_enu_at(fuser: GpsInsFuser, target_t: float) -> tuple[float, float]:
  """
  在 Ring Buffer 歷史中針對目標時刻 target_t（通常為 t - liveLatency）線性插值融合 ENU (E, N)，
  使斷訊壓力測試與延遲到達的原始 GPS 處於同一時間基準。
  """
  hist = list(fuser.history)
  if not hist:
    return float(fuser.x[0]), float(fuser.x[1])
  if target_t <= hist[0].t:
    return float(hist[0].x[0]), float(hist[0].x[1])
  if target_t >= hist[-1].t:
    return float(hist[-1].x[0]), float(hist[-1].x[1])
  for i in range(len(hist) - 1, 0, -1):
    e0, e1 = hist[i - 1], hist[i]
    if e0.t <= target_t <= e1.t:
      span = max(e1.t - e0.t, 1e-6)
      alpha = (target_t - e0.t) / span
      e_val = float(e0.x[0]) + alpha * (float(e1.x[0]) - float(e0.x[0]))
      n_val = float(e0.x[1]) + alpha * (float(e1.x[1]) - float(e0.x[1]))
      return e_val, n_val
  return float(fuser.x[0]), float(fuser.x[1])


def replay_rlog(
  rlog_path: str | list[str],
  dropout_windows: list[tuple[float, float]],
  segment_slice: tuple[int, int] | None = None,
  export_geojson: str | None = None,
  export_html: str | None = None,
) -> None:
  """
  讀取單一 rlog 檔、整個 route 資料夾，或多個 realdata segment 路徑，依序串接進行 20Hz 離線回放與斷訊壓力測試。
  """
  try:
    from openpilot.tools.lib.logreader import LogReader  # type: ignore
  except ImportError as exc:
    raise RuntimeError(
      "找不到 openpilot.tools.lib.logreader，請在 openpilot / CandyPilot 環境下執行 --rlog 回放。"
    ) from exc

  rlog_files = resolve_rlog_files(rlog_path, segment_slice=segment_slice)
  display_path = (
    rlog_path
    if isinstance(rlog_path, str)
    else (rlog_path[0] if len(rlog_path) == 1 else f"{Path(rlog_files[0]).parent.parent} ({len(rlog_files)} segments)")
  )
  print(f"共找到 {len(rlog_files)} 個 segment 檔案，開始依序回放...")

  from openpilot.common.params import Params  # type: ignore
  fuser = GpsInsFuser(params_backend=Params())

  t0: float | None = None
  latest_car = CarStateSample(t=0.0, v_ego=0.0)
  latest_cam: CameraOdometrySample | None = None

  fused_pts: list[dict[str, Any]] = []
  raw_gps_pts: list[dict[str, Any]] = []
  dropout_gt_pts: list[dict[str, Any]] = []
  dropout_eval_errors: list[float] = []
  dropout_window_errors: list[list[float]] = [[] for _ in dropout_windows]

  for seg_i, seg_file in enumerate(rlog_files, start=1):
    print(f"  [{seg_i}/{len(rlog_files)}] 讀取 {seg_file}")
    lr = LogReader(seg_file)
    for msg in lr:
      which = msg.which()
      t = msg.logMonoTime * 1e-9
      if t0 is None:
        t0 = t
      rel_t = t - t0

      if which == "carParams":
        cp = msg.carParams
        fuser.update_vehicle_params(wheelbase=cp.wheelbase)

      elif which == "vehicleParameters":
        vp = msg.vehicleParameters
        fuser.update_vehicle_params(
          steer_ratio=vp.steerRatio,
          angle_offset_deg=vp.angleOffsetDeg,
        )

      elif which == "extrinsicsCalibration":
        rpy = list(msg.extrinsicsCalibration.rpyCalib)
        if len(rpy) == 3:
          fuser.update_extrinsics((float(rpy[0]), float(rpy[1]), float(rpy[2])))

      elif which == "carState":
        cs = msg.carState
        ws = cs.wheelSpeeds
        wheel_tuple = (float(ws.fl), float(ws.fr), float(ws.rl), float(ws.rr)) if ws is not None else None
        latest_car = CarStateSample(
          t=t,
          v_ego=float(cs.vEgo),
          wheel_speeds=wheel_tuple,
          standstill=bool(cs.standstill),
          gear_shifter=str(cs.gearShifter),
          steering_angle_deg=float(cs.steeringAngleDeg),
          a_ego=float(cs.aEgo),
        )

      elif which == "cameraOdometry":
        if msg.valid:
          co = msg.cameraOdometry
          trans = list(co.trans)
          rot = list(co.rot)
          if len(trans) >= 3 and len(rot) >= 3:
            tc = fuser.calib_from_device @ np.array(trans[:3], dtype=float)
            rc = fuser.calib_from_device @ np.array(rot[:3], dtype=float)
            latest_cam = CameraOdometrySample(
              t=t,
              v_forward=float(tc[0]),
              v_up=-float(tc[2]),
              pitch_rate=float(rc[1]),
              yaw_rate_cw=float(rc[2]),
              valid=True,
            )
        else:
          latest_cam = None

      elif which in ("gpsLocation", "gpsLocationExternal"):
        g = getattr(msg, which)
        gps_sample = GpsMeasurement(
          t=t,
          lat=float(g.latitude),
          lon=float(g.longitude),
          alt=float(g.altitude),
          bearing_deg=float(g.bearingDeg),
          speed=float(g.speed),
          horizontal_accuracy=float(g.horizontalAccuracy),
          vertical_accuracy=float(g.verticalAccuracy),
          bearing_accuracy_deg=float(g.bearingAccuracyDeg),
          speed_accuracy=float(g.speedAccuracy),
          has_fix=bool(g.hasFix),
          source=which,
          latency=None,
        )
        if gps_sample.has_fix and abs(gps_sample.lat) <= 90.0 and abs(gps_sample.lon) <= 180.0:
          raw_gps_pts.append({"t": rel_t, "lat": gps_sample.lat, "lon": gps_sample.lon, "alt": gps_sample.alt})

        matched_win_idx = next((idx for idx, (s, e) in enumerate(dropout_windows) if s <= rel_t <= e), None)
        if matched_win_idx is not None:
          if gps_sample.has_fix and fuser.initialized and fuser.enu_frame is not None:
            dropout_gt_pts.append({"t": rel_t, "lat": gps_sample.lat, "lon": gps_sample.lon, "alt": gps_sample.alt})
            lat_sec = fuser.get_latency_state(which).latency_sec
            e_aligned, n_aligned = _interp_fused_enu_at(fuser, t - lat_sec)
            gt_enu = fuser.enu_frame.geodetic_to_enu(gps_sample.lat, gps_sample.lon, gps_sample.alt)
            err_2d = math.hypot(e_aligned - gt_enu[0], n_aligned - gt_enu[1])
            dropout_eval_errors.append(err_2d)
            dropout_window_errors[matched_win_idx].append(err_2d)
        elif msg.valid:
          fuser.update_gps(gps_sample)

      elif which == "deviceMotion":
        dm_raw = msg.deviceMotion
        w = dm_raw.angularVelocityDevice
        o = dm_raw.orientationNED
        orient = None
        if o.valid and math.isfinite(o.x) and math.isfinite(o.y) and math.isfinite(o.z):
          orient = fuser.car_orientation_ned((float(o.x), float(o.y), float(o.z)))
        dm = DeviceMotionSample(
          t=t,
          angular_velocity_device=(float(w.x), float(w.y), float(w.z)),
          orientation_ned=orient,
          valid=bool(msg.valid),
        )
        fuser.predict(dm, latest_car, cam_odom=latest_cam)
        st = fuser.get_state(t)
        if st.valid:
          fused_pts.append({
            "t": rel_t,
            "lat": st.lat,
            "lon": st.lon,
            "alt": st.alt,
            "delta_alt_15s": st.delta_alt_15s_m,
            "grade_pct": st.road_grade_pct,
            "h_std": st.horizontal_std_m,
            "gps_dropout": st.gps_dropout_sec,
            "pos_err": st.position_error_m,
          })

  fuser.save_live_params(force=True)
  final_st = fuser.get_state()

  print("=" * 68)
  print(f"離線回放完成：{display_path}（共 {len(rlog_files)} 段 segment）")
  print(f"  有效融合點數：{len(fused_pts)} | 原始 GPS 點數：{len(raw_gps_pts)}")
  print(f"  最終輪速 liveOffset ：scale={final_st.wheel_speed_scale:.5f}, "
        f"offset={final_st.wheel_speed_offset:+.4f} m/s (樣本數={final_st.live_offset_samples})")
  print(f"  最終接收器 liveLatency：{final_st.gps_latency_sec * 1000:.1f} ms "
        f"(樣本數={final_st.live_latency_samples})")
  valid_pos_errs = [p["pos_err"] for p in fused_pts if math.isfinite(p["pos_err"])]
  if valid_pos_errs:
    print(f"  GPS-INS 2D 實際誤差（positionError）：平均={float(np.mean(valid_pos_errs)):.2f} m | "
          f"P95={float(np.percentile(valid_pos_errs, 95)):.2f} m")
  if dropout_eval_errors:
    rmse = float(np.sqrt(np.mean(np.square(dropout_eval_errors))))
    p95 = float(np.percentile(dropout_eval_errors, 95))
    max_e = float(max(dropout_eval_errors))
    print(f"  [GPS 斷訊壓力測試（延遲對齊）] 區間={dropout_windows} | 比對點數={len(dropout_eval_errors)}")
    print(f"    整體水平 RMSE={rmse:.2f} m | P95={p95:.2f} m | 最大漂移={max_e:.2f} m")
    if len(dropout_windows) > 1:
      for win, errs in zip(dropout_windows, dropout_window_errors):
        if errs:
          w_rmse = float(np.sqrt(np.mean(np.square(errs))))
          w_max = float(max(errs))
          print(f"      區間 {win}: 點數={len(errs)} | RMSE={w_rmse:.2f} m | 最大漂移={w_max:.2f} m")
  print("=" * 68)

  if export_geojson:
    _export_geojson(export_geojson, fused_pts, raw_gps_pts)
    print(f"已匯出 GeoJSON：{export_geojson}")
  if export_html:
    _export_html_map(export_html, fused_pts, raw_gps_pts, dropout_gt_pts)
    print(f"已匯出互動式地圖：{export_html}")


def main() -> None:
  parser = argparse.ArgumentParser(description="gps_ins_fuser 測試與 openpilot rlog / route 離線回放驗證工具")
  parser.add_argument(
    "--rlog",
    nargs="+",
    default=None,
    help="單一 rlog 檔、route 資料夾，或多個 realdata segment 路徑（支援 * 展開；省略則執行內建單元測試）",
  )
  parser.add_argument("--segments", type=str, default=None, help="僅回放指定 segment 範圍 START:END（例如 0:5），於多段 segment 模式生效")
  parser.add_argument("--dropout", action="append", default=[], help="注入 GPS 斷訊區間 START:END 秒（可重複指定，跨 segment 自動連續計算）")
  parser.add_argument("--export-geojson", type=str, default=None, help="匯出軌跡 GeoJSON 路徑")
  parser.add_argument("--export-html", type=str, default=None, help="匯出 Leaflet 互動地圖 HTML 路徑")
  args = parser.parse_args()

  if args.rlog:
    windows = _parse_dropout_windows(args.dropout)
    seg_slice = _parse_segment_slice(args.segments)
    replay_rlog(
      rlog_path=args.rlog,
      dropout_windows=windows,
      segment_slice=seg_slice,
      export_geojson=args.export_geojson,
      export_html=args.export_html,
    )
  else:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGpsInsFuserSynthetic)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
  main()
