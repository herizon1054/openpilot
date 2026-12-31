"""
gps_ins_fuser.py
================
專為 comma 裝置（openpilot / sunnypilot / CandyPilot）設計的 20Hz 3D 慣性導航與 GNSS 融合引擎，
同時支援離線 rlog 回放呼叫與上車獨立 Cereal daemon 執行（發佈新的 `gpsLocationIns` 訊息）。

設計目標：
1. 以局部切平面座標系（WGS84 <-> ECEF <-> ENU）搭配 9 維 Error-State Kalman Filter（ESKF），
   融合以下感測器訊號：
   - gpsLocation / gpsLocationExternal：
     * 線上自動學習延遲 liveLatency（不寫死經驗值），透過加減速速度波形對齊與轉彎航向波形對齊收斂。
     * Ring Buffer 回溯重播（Re-propagation）延遲補償。
     * 依 horizontalAccuracy 動態調整觀測權重與 3-sigma Mahalanobis 多路徑跳點剔除。
   - deviceMotion + extrinsicsCalibration：20Hz 去偏 3D 角速度與姿態（比 20Hz 抽樣原始 IMU 更精準），
     並於本濾波器內額外追蹤殘餘零偏（Residual Bias）。
   - carState（vEgo、wheelSpeeds 四輪輪速、standstill、gearShifter、steeringAngleDeg）
     + vehicleParameters（steerRatio、angleOffsetDeg）+ carParams（wheelbase）：
     支援四輪抗打滑輪速融合（未填入四輪輪速時自動退回 vEgo）、停等紅燈 ZUPT/ZARU 零偏收斂、
     倒車反號保護、低速單軌轉向驗證。
   - cameraOdometry（來自 modelV2）：提供 3D 速度與俯仰坡度輔助，協助高架匝道爬升判別與打滑驗證。
   - 不採用 magnetometer（磁力計），避免車體金屬與馬達干擾航向角。
2. 內建輪速 liveOffset（v_true = s_v * v_wheel + b_v）與接收器延遲 liveLatency 線上動態校準，
   兩者學習區間互斥（直線穩速學 liveOffset；加減速與轉彎學 liveLatency），並持久化至 Params。
3. 發佈新的 Cereal 訊息 `gpsLocationIns`（20Hz），輸出 3D 位置、航向、水平／垂直標準差、
   短時爬升高度（deltaAlt15s）、估計坡度、GPS 斷訊時間、liveOffset 與 liveLatency 供下游地圖匹配使用。

座標與角度慣例（嚴格統一）：
- ENU 座標系：E（東向為正）、N（北向為正）、U（天向／海拔向上為正），單位：公尺（m）。
- 航向角 yaw（heading）：以正北為 0 rad，順時針向東為正（與 GPS bearingDeg 一致，0°=北, 90°=東）。
- 俯仰角 pitch：車頭向上爬坡為正（rad）。
- 偏航角速度 yaw_rate：順時針右轉為正（rad/s，與 yaw 增量方向一致）。
--------------------------------------------------------------------------------
"""

from __future__ import annotations
import numpy as np

import json
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import openpilot.cereal.messaging as messaging

from opendbc.car.structs import car
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params

# ==============================================================================
# WGS84 地球橢球體常數與濾波器參數
# ==============================================================================
WGS84_A = 6378137.0                          # 赤道半徑 (m)
WGS84_F = 1.0 / 298.257223563                # 扁率
WGS84_E2 = 2.0 * WGS84_F - WGS84_F ** 2      # 第一偏心率平方
WGS84_B = WGS84_A * (1.0 - WGS84_F)          # 極半徑 (m)

# 濾波器安全門檻常數
MAX_DT = 1.0                   # 單步最大預測時間間隔 (s)，超過視為資料中斷
MIN_DT = 1e-4                  # 單步最小時間間隔 (s)
RING_BUFFER_SIZE = 60          # 20Hz 下保留 3 秒歷史狀態，涵蓋最大 1.5s GPS 延遲回溯
ALT_HISTORY_WINDOW_SEC = 15.0  # 計算高架匝道短時爬升高度的時間視窗 (s)
RESET_DISTANCE_M = 100.0       # GPS 與預測位置偏差超過此距離 (m) 時執行重置
MAX_GPS_REJECTS = 5            # 連續拒收 GPS 次數達上限後強制重置，避免濾波器鎖死
MAHALANOBIS_GATE_2D = 9.21     # 2 自由度卡方分佈 99% 信賴門檻（約 3-sigma）
MAX_VALID_POS_STD_M = 50.0     # 水平標準差小於此值視為有效融合輸出
GPS_TIMEOUT_SEC = 2.0          # 超過此秒數沒收到有效 GPS 視為進入斷訊續航狀態

# 線上學習 GPS 延遲（liveLatency）參數：不寫死各型號經驗值，從中性先驗自動收斂
INITIAL_GPS_LATENCY_SEC = 0.20   # 中性初始延遲 (s)
INITIAL_LATENCY_STD_SEC = 0.35   # 初始不確定度較寬，方便快速收斂到任意接收器（0.05s ~ 1.0s）
GPS_LATENCY_MIN_SEC = 0.00       # 延遲下限 (s)
GPS_LATENCY_MAX_SEC = 1.50       # 延遲上限 (s)
LATENCY_MIN_ACCEL_MPS2 = 0.60    # 速度波形對齊所需最小加減速度 (m/s^2)
LATENCY_MIN_YAWRATE_RAD = 0.08   # 航向波形對齊所需最小轉彎角速度 (rad/s)
LATENCY_MAX_GPS_ACC_M = 8.0      # 學習延遲時的水平精度門檻 (m)
LATENCY_MAX_STEP_DELTA = 0.80    # 單次量測延遲殘差離群保護上限 (s)

# 輪速 liveOffset 安全範圍與學習門檻（僅在直線穩速學習，與 liveLatency 完全互斥解耦）
WHEEL_SCALE_MIN = 0.90
WHEEL_SCALE_MAX = 1.10
WHEEL_OFFSET_MIN = -0.50         # m/s
WHEEL_OFFSET_MAX = 0.50          # m/s
LIVE_OFFSET_MIN_SPEED = 10.0     # 至少 36 km/h 以上才學習比例因子，減少低速誤差放大
LIVE_OFFSET_MAX_YAW_RATE = 0.05  # 直線行駛門檻 (rad/s)
LIVE_OFFSET_MAX_ACCEL = 0.50     # 穩速行駛門檻 (m/s^2)
LIVE_OFFSET_MAX_GPS_ACC = 5.0    # 開闊高精度 GPS 門檻 (m)
LIVE_OFFSET_MAX_SPD_ACC = 0.5    # GPS 速度精度門檻 (m/s)
LIVE_PARAMS_SAVE_INTERVAL = 60.0 # 定期持久化間隔 (s)

# ESKF 狀態向量索引（共 9 維）
# [E, N, U, yaw, pitch, bg_z, bg_y, v_scale, v_offset]
IDX_E = 0
IDX_N = 1
IDX_U = 2
IDX_YAW = 3
IDX_PITCH = 4
IDX_BG_Z = 5      # 偏航角速度殘餘零偏 (rad/s)
IDX_BG_Y = 6      # 俯仰角速度殘餘零偏 (rad/s)
IDX_V_SCALE = 7   # 輪速比例因子 s_v (無因次，初始 1.0)
IDX_V_OFFSET = 8  # 輪速常數偏移 b_v (m/s，初始 0.0)
STATE_DIM = 9


def wrap_angle(angle_rad: float) -> float:
  """將角度正規化至 [-pi, pi) 區間，避免跨 0/2pi 時計算殘差跳變。"""
  return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def rot_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
  """
  由歐拉角 (roll, pitch, yaw) 建立旋轉矩陣 R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。
  與 openpilot.common.transformations.orientation.rot_from_euler 一致，
  讓本模組可脫離 openpilot 環境獨立執行離線測試。
  """
  cr, sr = math.cos(roll), math.sin(roll)
  cp, sp = math.cos(pitch), math.sin(pitch)
  cy, sy = math.cos(yaw), math.sin(yaw)
  rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
  ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
  rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
  return rz @ ry @ rx


# ==============================================================================
# WGS84 <-> ECEF <-> Local ENU 精確座標轉換
# ==============================================================================
class LocalENUFrame:
  """
  以某個 WGS84 參考點為原點建立局部切平面座標系（East-North-Up）。
  使用精確橢球體轉換（非圓球近似），在原點半徑數十公里內可達次毫米級幾何精度。
  """

  def __init__(self, ref_lat_deg: float, ref_lon_deg: float, ref_alt_m: float = 0.0):
    self.ref_lat_deg = float(ref_lat_deg)
    self.ref_lon_deg = float(ref_lon_deg)
    self.ref_alt_m = float(ref_alt_m)
    self._lat0 = math.radians(self.ref_lat_deg)
    self._lon0 = math.radians(self.ref_lon_deg)
    self._ecef0 = self.geodetic_to_ecef(self.ref_lat_deg, self.ref_lon_deg, self.ref_alt_m)

    slat, clat = math.sin(self._lat0), math.cos(self._lat0)
    slon, clon = math.sin(self._lon0), math.cos(self._lon0)
    self._R_ecef_to_enu = np.array([
      [-slon, clon, 0.0],
      [-slat * clon, -slat * slon, clat],
      [clat * clon, clat * slon, slat],
    ], dtype=float)
    self._R_enu_to_ecef = self._R_ecef_to_enu.T

  @staticmethod
  def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    """將 WGS84 經緯度與橢球高轉換為地心地固座標 ECEF (X, Y, Z)。"""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    slat, clat = math.sin(lat), math.cos(lat)
    slon, clon = math.sin(lon), math.cos(lon)
    n_val = WGS84_A / math.sqrt(1.0 - WGS84_E2 * slat * slat)
    x = (n_val + alt_m) * clat * clon
    y = (n_val + alt_m) * clat * slon
    z = (n_val * (1.0 - WGS84_E2) + alt_m) * slat
    return np.array([x, y, z], dtype=float)

  @staticmethod
  def ecef_to_geodetic(ecef: np.ndarray) -> tuple[float, float, float]:
    """使用迭代法將 ECEF (X, Y, Z) 精確反算為 WGS84 (lat_deg, lon_deg, alt_m)。"""
    x, y, z = float(ecef[0]), float(ecef[1]), float(ecef[2])
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
      slat = math.sin(lat)
      n_val = WGS84_A / math.sqrt(1.0 - WGS84_E2 * slat * slat)
      alt = p / max(math.cos(lat), 1e-12) - n_val
      lat_new = math.atan2(z, p * (1.0 - WGS84_E2 * n_val / max(n_val + alt, 1e-12)))
      if abs(lat_new - lat) < 1e-12:
        lat = lat_new
        break
      lat = lat_new
    slat = math.sin(lat)
    n_val = WGS84_A / math.sqrt(1.0 - WGS84_E2 * slat * slat)
    if abs(math.cos(lat)) > 1e-9:
      alt = p / math.cos(lat) - n_val
    else:
      alt = abs(z) / max(abs(slat), 1e-9) - n_val * (1.0 - WGS84_E2)
    return math.degrees(lat), math.degrees(lon), float(alt)

  def geodetic_to_enu(self, lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    """將 WGS84 座標轉為局部 ENU (e, n, u) 公尺座標。"""
    ecef = self.geodetic_to_ecef(lat_deg, lon_deg, alt_m)
    return self._R_ecef_to_enu @ (ecef - self._ecef0)

  def enu_to_geodetic(self, enu: np.ndarray) -> tuple[float, float, float]:
    """將局部 ENU (e, n, u) 公尺座標轉回 WGS84 (lat_deg, lon_deg, alt_m)。"""
    ecef = self._ecef0 + self._R_enu_to_ecef @ enu
    return self.ecef_to_geodetic(ecef)


# ==============================================================================
# 持久化介面（對應 openpilot Params）
# ==============================================================================
class ParamsBackend(Protocol):
  """抽象化 Params 讀寫介面（相容 ParamKeyType.JSON 直接讀寫 dict）。"""

  def get(self, key: str) -> Any:
    ...

  def put(self, key: str, value: Any) -> None:
    ...



# ==============================================================================
# 線上 GPS 延遲估測器（liveLatency：不寫死經驗值，依接收器來源獨立學習）
# ==============================================================================
@dataclass(slots=True)
class LatencyChannelState:
  """單一 GPS 來源（如 gpsLocation 或 gpsLocationExternal）的 1D 卡爾曼延遲狀態。"""
  latency_sec: float = INITIAL_GPS_LATENCY_SEC
  var_sec2: float = INITIAL_LATENCY_STD_SEC ** 2
  samples: int = 0

  def update(self, meas_latency: float, meas_var: float) -> bool:
    """
    以 1D 卡爾曼濾波更新延遲估計，並保留微量過程雜訊，
    讓更換不同外接 GNSS 接收器或韌體時仍能逐步自動追蹤適應。
    """
    if not (math.isfinite(meas_latency) and math.isfinite(meas_var) and meas_var > 0.0):
      return False
    meas_clamped = float(np.clip(meas_latency, GPS_LATENCY_MIN_SEC, GPS_LATENCY_MAX_SEC))
    # 離群值保護：避免單筆異常量測大幅拉偏延遲
    if abs(meas_clamped - self.latency_sec) > LATENCY_MAX_STEP_DELTA and self.samples >= 10:
      return False
    # 施加微量過程雜訊（使長期不確定度不會完全鎖死為 0，保有換模組後的適應力）
    p_pred = min(self.var_sec2 + 1e-5, INITIAL_LATENCY_STD_SEC ** 2)
    k = p_pred / (p_pred + meas_var)
    self.latency_sec = float(np.clip(
      self.latency_sec + k * (meas_clamped - self.latency_sec),
      GPS_LATENCY_MIN_SEC,
      GPS_LATENCY_MAX_SEC,
    ))
    self.var_sec2 = max((1.0 - k) * p_pred, 0.005 ** 2)
    self.samples += 1
    return True


# ==============================================================================
# 標準化感測器輸入與融合輸出資料結構
# ==============================================================================
@dataclass(slots=True)
class GpsMeasurement:
  """標準化 GNSS 觀測資料（對應 gpsLocation 或 gpsLocationExternal）。"""
  t: float
  lat: float
  lon: float
  alt: float = 0.0
  bearing_deg: float = math.nan
  speed: float = math.nan
  horizontal_accuracy: float = math.nan
  vertical_accuracy: float = math.nan
  bearing_accuracy_deg: float = math.nan
  speed_accuracy: float = math.nan
  has_fix: bool = False
  source: str = "gpsLocationExternal"
  latency: float | None = None  # 若為 None，自動使用 liveLatency 線上學習值


@dataclass(slots=True)
class DeviceMotionSample:
  """
  標準化 deviceMotion 樣本（20Hz）。
  angular_velocity_device: (wx, wy, wz) 裝置座標系角速度 (rad/s)
  orientation_ned: 可選 (roll, pitch, yaw) 來自 deviceMotion 的姿態參考 (rad)
  """
  t: float
  angular_velocity_device: tuple[float, float, float]
  orientation_ned: tuple[float, float, float] | None = None
  valid: bool = True


@dataclass(slots=True)
class CarStateSample:
  """標準化車輛狀態樣本（對應 carState）。"""
  t: float
  v_ego: float
  wheel_speeds: tuple[float, float, float, float] | None = None  # (fl, fr, rl, rr) m/s
  standstill: bool = False
  gear_shifter: str = "drive"      # "drive", "reverse", "park", "neutral", "unknown"
  steering_angle_deg: float = 0.0
  a_ego: float = 0.0


@dataclass(slots=True)
class VehicleParamsSample:
  """車輛運動學參數（對應 vehicleParameters + carParams）。"""
  steer_ratio: float = 15.0
  angle_offset_deg: float = 0.0
  wheelbase: float = 2.70
  track_width: float = 1.55        # 輪距 (m)，用於四輪左右速差交叉驗證


@dataclass(slots=True)
class CameraOdometrySample:
  """
  標準化視覺里程計樣本（對應 modelV2 / cameraOdometry）。
  本介面約定為車體座標系 (v_forward, v_up) (m/s) 與 (pitch_rate, yaw_rate_cw) (rad/s)。
  """
  t: float
  v_forward: float
  v_up: float = 0.0
  pitch_rate: float = 0.0
  yaw_rate_cw: float = 0.0
  trans_std_forward: float = 1.0
  trans_std_up: float = 0.5
  valid: bool = True


@dataclass(slots=True)
class _HistoryEntry:
  """Ring Buffer 單筆快照：保存預測狀態、車速、加減速與角速度，供延遲回溯與 liveLatency 學習。"""
  t: float
  x: np.ndarray
  P: np.ndarray
  dt: float
  v_wheel_signed: float
  v_est_signed: float
  a_ego: float
  yaw_rate_meas: float
  yaw_rate_corr: float
  pitch_rate_meas: float
  standstill: bool
  is_reverse: bool
  steer_yaw_rate: float | None
  cam_v_up: float | None
  cam_pitch_rate: float | None
  dm_pitch: float | None


@dataclass(slots=True)
class FusedGpsInsState:
  """融合後的 3D 定位輸出（含高架／平面、並行路判別、liveOffset 與 liveLatency 資訊）。"""
  t: float
  valid: bool
  gps_ok: bool
  gps_dropout_sec: float
  lat: float
  lon: float
  alt: float
  enu_e: float
  enu_n: float
  enu_u: float
  speed_mps: float
  heading_deg: float
  pitch_deg: float
  horizontal_std_m: float
  vertical_std_m: float
  heading_std_deg: float
  delta_alt_15s_m: float     # 過去 15 秒相對海拔變化量（上高架匝道通常為 +5m ~ +12m）
  road_grade_pct: float      # 估計道路坡度 (%)
  wheel_speed_scale: float   # liveOffset 比例因子 s_v
  wheel_speed_offset: float  # liveOffset 常數偏移 b_v (m/s)
  live_offset_samples: int   # 累計有效 liveOffset 更新次數
  gps_latency_sec: float     # 當前使用來源之 liveLatency 估計值 (s)
  live_latency_samples: int  # 當前使用來源之 liveLatency 更新次數
  position_error_m: float    # 最新一次 GPS 與慣導預測之間的實際 2D 誤差距離 (m)，尚無資料時為 NaN


# ==============================================================================
# 核心 20Hz 3D ENU ESKF 融合引擎
# ==============================================================================
class GpsInsFuser:
  """
  20Hz 3D ENU Error-State Kalman Filter（ESKF）。
  核心特性：
  1. 以輪速 + NHC（非完整約束）驅動 3D 位置推進，避免純加速度計二次積分發散。
  2. 線上自動學習接收器延遲（liveLatency），搭配 Ring Buffer 回溯重播實現精確延遲補償。
  3. 整合 standstill（ZUPT/ZARU）、gearShifter（倒車反號）、四輪輪速抗打滑（未填四輪輪速時自動退回 vEgo）、
     vehicleParameters（steerRatio 低速單軌驗證）與 cameraOdometry（視覺坡度與打滑輔助）。
  4. 內建輪速 liveOffset 與 liveLatency 線上學習，定期持久化至 Params。
  """

  PARAM_KEY_LIVE_PARAMS = "GpsInsLiveParams"

  def __init__(
    self,
    params_backend: ParamsBackend | None = None,
    vehicle_params: VehicleParamsSample | None = None,
    drive_axle: str = "auto",
  ):
    self.params_backend = params_backend
    self.vehicle_params = vehicle_params or VehicleParamsSample()
    self.drive_axle = drive_axle

    # 外參旋轉矩陣（device -> calibrated car frame）
    self.calib_from_device: np.ndarray = np.eye(3, dtype=float)
    # 局部 ENU 座標系原點（收到第一筆有效 GPS 時初始化）
    self.enu_frame: LocalENUFrame | None = None

    # ESKF 狀態向量與協方差矩陣
    self.x: np.ndarray = np.zeros(STATE_DIM, dtype=float)
    self.x[IDX_V_SCALE] = 1.0
    self.x[IDX_V_OFFSET] = 0.0
    self.P: np.ndarray = np.diag([
      1e4, 1e4, 1e4,   # E, N, U 初始不確定度
      math.pi ** 2,    # yaw 初始不確定度
      0.1 ** 2,        # pitch 初始不確定度
      0.02 ** 2,       # bg_z 初始殘餘零偏標準差 ~1.1 deg/s
      0.02 ** 2,       # bg_y
      0.03 ** 2,       # v_scale 初始標準差 3%
      0.10 ** 2,       # v_offset 初始標準差 0.1 m/s
    ]).astype(float)

    self.initialized: bool = False
    self.heading_initialized: bool = False
    self.last_predict_t: float | None = None
    self.last_gps_t: float | None = None
    self.gps_rejects: int = 0

    # 歷史環形緩衝區（供 GPS 延遲補償回溯重播與 liveLatency 波形對齊）
    self.history: deque[_HistoryEntry] = deque(maxlen=RING_BUFFER_SIZE)
    self.alt_history: deque[tuple[float, float]] = deque(maxlen=400)

    # 依 GPS 來源分別維護的線上延遲學習狀態（不再寫死各模組經驗延遲）
    self.latency_states: dict[str, LatencyChannelState] = {}
    self._active_gps_source: str = "gpsLocationExternal"

    # 最新狀態快取
    self._last_speed_mps: float = 0.0
    self._last_yaw_rate_cw: float = 0.0
    self._last_a_ego: float = 0.0
    self._last_standstill: bool = False
    self._last_is_reverse: bool = False
    self._last_v_wheel_raw: float = 0.0
    self._last_position_error_m: float = math.nan

    # liveOffset 統計與持久化計時
    self.live_offset_samples: int = 0
    self._last_param_save_t: float = -1e9

    # 啟動時從 Params 載入過去學到的 liveOffset 與 liveLatency
    self._load_live_params()

  # ----------------------------------------------------------------------------
  # 外參、車輛參數、liveLatency 查詢與 Params 持久化
  # ----------------------------------------------------------------------------
  def get_latency_state(self, source: str) -> LatencyChannelState:
    """取得指定 GPS 來源的延遲學習狀態，若尚未建立則以中性先驗初始化。"""
    if source not in self.latency_states:
      self.latency_states[source] = LatencyChannelState()
    return self.latency_states[source]

  def update_extrinsics(self, rpy_calib: tuple[float, float, float]) -> None:
    """更新 device -> vehicle 的外參歐拉角 (roll, pitch, yaw)。"""
    if len(rpy_calib) == 3 and all(math.isfinite(v) for v in rpy_calib):
      self.calib_from_device = rot_from_euler_xyz(rpy_calib[0], rpy_calib[1], rpy_calib[2]).T

  def car_orientation_ned(self, orientation_ned_device: tuple[float, float, float]) -> tuple[float, float, float]:
    """裝置姿態（deviceMotion.orientationNED 的 roll / pitch / yaw）→ 車身（calibrated frame）姿態"""
    r = rot_from_euler_xyz(*orientation_ned_device) @ self.calib_from_device.T
    pitch = -math.asin(float(np.clip(r[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
    yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    return roll, pitch, yaw

  def update_vehicle_params(
    self,
    steer_ratio: float | None = None,
    angle_offset_deg: float | None = None,
    wheelbase: float | None = None,
  ) -> None:
    """即時更新來自 vehicleParameters / carParams 的動態轉向比與偏移。"""
    if steer_ratio is not None and math.isfinite(steer_ratio) and 5.0 < steer_ratio < 35.0:
      self.vehicle_params.steer_ratio = float(steer_ratio)
    if angle_offset_deg is not None and math.isfinite(angle_offset_deg) and abs(angle_offset_deg) < 20.0:
      self.vehicle_params.angle_offset_deg = float(angle_offset_deg)
    if wheelbase is not None and math.isfinite(wheelbase) and 1.5 < wheelbase < 6.0:
      self.vehicle_params.wheelbase = float(wheelbase)

  def _load_live_params(self) -> None:
    """從 Params 載入歷史保存的 liveOffset 與各來源 liveLatency。"""
    if self.params_backend is None:
      return
    raw = self.params_backend.get(self.PARAM_KEY_LIVE_PARAMS)
    if not raw:
      return
    try:
      if isinstance(raw, dict):
        data = raw
      else:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        data = json.loads(text)
      if not isinstance(data, dict):
        return

      # 1. 還原輪速 liveOffset
      scale = float(data.get("wheel_speed_scale", 1.0))
      offset = float(data.get("wheel_speed_offset", 0.0))
      samples = int(data.get("samples", data.get("live_offset_samples", 0)))
      if WHEEL_SCALE_MIN <= scale <= WHEEL_SCALE_MAX and WHEEL_OFFSET_MIN <= offset <= WHEEL_OFFSET_MAX:
        self.x[IDX_V_SCALE] = scale
        self.x[IDX_V_OFFSET] = offset
        self.live_offset_samples = max(0, samples)
        if samples >= 50:
          self.P[IDX_V_SCALE, IDX_V_SCALE] = 0.008 ** 2
          self.P[IDX_V_OFFSET, IDX_V_OFFSET] = 0.05 ** 2

      # 2. 還原各來源 GPS liveLatency
      lat_map = data.get("gps_latencies", {})
      if isinstance(lat_map, dict):
        for src, info in lat_map.items():
          if isinstance(info, dict):
            lat_s = float(info.get("latency_sec", INITIAL_GPS_LATENCY_SEC))
            lat_n = int(info.get("samples", 0))
            if GPS_LATENCY_MIN_SEC <= lat_s <= GPS_LATENCY_MAX_SEC:
              var_s2 = 0.03 ** 2 if lat_n >= 20 else INITIAL_LATENCY_STD_SEC ** 2
              self.latency_states[str(src)] = LatencyChannelState(
                latency_sec=lat_s, var_sec2=var_s2, samples=max(0, lat_n)
              )
    except (ValueError, TypeError, json.JSONDecodeError):
      pass

  def save_live_params(self, force: bool = False, current_t: float | None = None) -> bool:
    """將目前學到的輪速 liveOffset 與各來源 liveLatency 一起寫入 Params 保存。"""
    if self.params_backend is None:
      return False
    now_t = current_t if current_t is not None else (self.last_predict_t or 0.0)
    if not force and (now_t - self._last_param_save_t) < LIVE_PARAMS_SAVE_INTERVAL:
      return False
    payload = {
      "wheel_speed_scale": round(float(self.x[IDX_V_SCALE]), 6),
      "wheel_speed_offset": round(float(self.x[IDX_V_OFFSET]), 6),
      "live_offset_samples": int(self.live_offset_samples),
      "gps_latencies": {
        src: {
          "latency_sec": round(float(st.latency_sec), 5),
          "samples": int(st.samples),
        }
        for src, st in self.latency_states.items()
      },
    }
    self.params_backend.put(self.PARAM_KEY_LIVE_PARAMS, payload)
    self._last_param_save_t = now_t
    return True

  # 向下相容別名
  def save_live_offset(self, force: bool = False, current_t: float | None = None) -> bool:
    return self.save_live_params(force=force, current_t=current_t)

  # ----------------------------------------------------------------------------
  # 感測器前處理（四輪輪速融合、單軌模型）
  # ----------------------------------------------------------------------------
  def _fuse_wheel_speed(self, car: CarStateSample) -> tuple[float, float | None]:
    """
    融合四輪輪速與 vEgo，並計算可選的後輪左右速差偏航率。
    注意：在 openpilot 中 carState.wheelSpeeds 欄位永遠存在，若車款介面未填入四輪輪速，
    其預設值為 (0.0, 0.0, 0.0, 0.0)；因此僅在四輪輪速實際有值且與 vEgo 一致時才採用，
    否則安全退回 car.v_ego，避免將行進中的車速覆蓋成 0。
    """
    is_reverse = (car.gear_shifter.lower() == "reverse")
    v_ego_abs = abs(float(car.v_ego)) if math.isfinite(car.v_ego) else 0.0
    raw_speed = v_ego_abs
    wheel_diff_yaw: float | None = None

    if car.wheel_speeds is not None and len(car.wheel_speeds) == 4:
      fl, fr, rl, rr = [abs(float(w)) for w in car.wheel_speeds]
      if all(math.isfinite(w) and w >= 0.0 for w in (fl, fr, rl, rr)):
        if self.drive_axle == "fwd":
          ws_candidate = 0.5 * (rl + rr)
          ws_valid = (rl > 0.1 and rr > 0.1) if v_ego_abs > 0.5 else True
        elif self.drive_axle == "rwd":
          ws_candidate = 0.5 * (fl + fr)
          ws_valid = (fl > 0.1 and fr > 0.1) if v_ego_abs > 0.5 else True
        else:
          nonzero_wheels = [w for w in (fl, fr, rl, rr) if w > 0.1]
          ws_candidate = float(np.median([fl, fr, rl, rr]))
          ws_valid = (len(nonzero_wheels) >= 3) if v_ego_abs > 0.5 else True

        # 與 vEgo 進行合理性交叉檢查，避免未填輪速或異常單位覆寫有效車速
        if ws_valid and (v_ego_abs <= 0.5 or 0.5 * v_ego_abs <= ws_candidate <= 1.5 * v_ego_abs):
          raw_speed = ws_candidate
          if raw_speed > 2.0 and rl > 0.1 and rr > 0.1 and self.vehicle_params.track_width > 0.5:
            wheel_diff_yaw = (rl - rr) / self.vehicle_params.track_width

    if car.standstill:
      raw_speed = 0.0

    signed_speed = abs(raw_speed) * (1.0 if not is_reverse else -1.0)
    return signed_speed, wheel_diff_yaw

  def _compute_steer_yaw_rate(self, v_true: float, car: CarStateSample) -> float | None:
    """利用單軌模型與 vehicleParameters.steerRatio 估算低速偏航角速度（1~10 m/s）。"""
    if car.standstill or not (1.0 < abs(v_true) < 10.0):
      return None
    sr = self.vehicle_params.steer_ratio
    wb = self.vehicle_params.wheelbase
    if sr <= 5.0 or wb <= 1.0:
      return None
    road_wheel_rad = math.radians(-(car.steering_angle_deg - self.vehicle_params.angle_offset_deg) / sr)
    return (v_true / wb) * math.tan(road_wheel_rad)

  # ----------------------------------------------------------------------------
  # 歷史線性插值與線上 GPS 延遲學習（liveLatency）
  # ----------------------------------------------------------------------------
  def _interp_history_kinematics(
    self, hist_list: list[_HistoryEntry], query_t: float
  ) -> tuple[float, float, float, float, bool, bool] | None:
    """
    於 Ring Buffer 中針對精確時刻 query_t 進行線性插值，取得次 50ms 精度的歷史運動量：
    回傳：(v_est_signed, a_ego, yaw, yaw_rate_corr, standstill, is_reverse)
    """
    if len(hist_list) < 2:
      return None
    if query_t < hist_list[0].t or query_t > hist_list[-1].t:
      return None

    for i in range(len(hist_list) - 1, 0, -1):
      e0, e1 = hist_list[i - 1], hist_list[i]
      if e0.t <= query_t <= e1.t:
        span = max(e1.t - e0.t, 1e-6)
        alpha = (query_t - e0.t) / span
        v_interp = e0.v_est_signed + alpha * (e1.v_est_signed - e0.v_est_signed)
        a_interp = e0.a_ego + alpha * (e1.a_ego - e0.a_ego)
        yaw_interp = wrap_angle(float(e0.x[IDX_YAW]) + alpha * wrap_angle(float(e1.x[IDX_YAW] - e0.x[IDX_YAW])))
        yr_interp = e0.yaw_rate_corr + alpha * (e1.yaw_rate_corr - e0.yaw_rate_corr)
        return v_interp, a_interp, yaw_interp, yr_interp, (e0.standstill or e1.standstill), (e0.is_reverse or e1.is_reverse)
    return None

  def _learn_gps_latency(
    self,
    hist_list: list[_HistoryEntry],
    gps: GpsMeasurement,
    h_acc: float,
    lat_state: LatencyChannelState,
  ) -> None:
    """
    線上學習 GPS 接收器延遲 liveLatency（與 liveOffset 完全解耦）：
    1. 加減速波形對齊（|a_ego| >= 0.6 m/s^2）：d_tau = (v_ins(t - tau) - v_gps(t)) / a_ego(t - tau)
    2. 轉彎航向波形對齊（|yaw_rate| >= 0.08 rad/s）：d_tau = wrap(yaw_ins(t - tau) - yaw_gps(t)) / yaw_rate(t - tau)
    兩者皆不受 GPS 絕對位置系統偏差影響。
    """
    if h_acc > LATENCY_MAX_GPS_ACC_M or len(hist_list) < 4:
      return

    tau_hat = lat_state.latency_sec
    kin = self._interp_history_kinematics(hist_list, float(gps.t) - tau_hat)
    if kin is None:
      return
    v_hist, a_hist, yaw_hist, yr_hist, was_standstill, was_reverse = kin
    if was_standstill or was_reverse:
      return

    # 訊號 1：加減速速度波形對齊
    if (
      math.isfinite(gps.speed)
      and gps.speed > 3.0
      and math.isfinite(gps.speed_accuracy)
      and 0.0 < gps.speed_accuracy <= 0.40
      and abs(a_hist) >= LATENCY_MIN_ACCEL_MPS2
    ):
      delta_tau_spd = (v_hist - float(gps.speed)) / a_hist
      if abs(delta_tau_spd) < LATENCY_MAX_STEP_DELTA:
        sigma_v = max(float(gps.speed_accuracy), 0.12)
        meas_var = (sigma_v / abs(a_hist)) ** 2 + 0.025 ** 2
        lat_state.update(tau_hat + delta_tau_spd, meas_var)
        tau_hat = lat_state.latency_sec

    # 訊號 2：轉彎航向波形對齊（完全獨立於輪速比例因子，精準無偏）
    if (
      self.heading_initialized
      and math.isfinite(gps.bearing_deg)
      and math.isfinite(gps.speed)
      and gps.speed > 5.0
      and math.isfinite(gps.bearing_accuracy_deg)
      and 0.0 < gps.bearing_accuracy_deg < 5.0
      and abs(yr_hist) >= LATENCY_MIN_YAWRATE_RAD
    ):
      kin2 = self._interp_history_kinematics(hist_list, float(gps.t) - tau_hat)
      if kin2 is not None and abs(kin2[3]) >= LATENCY_MIN_YAWRATE_RAD:
        yaw_h2, yr_h2 = kin2[2], kin2[3]
        gps_yaw = wrap_angle(math.radians(gps.bearing_deg))
        delta_tau_yaw = wrap_angle(yaw_h2 - gps_yaw) / yr_h2
        if abs(delta_tau_yaw) < LATENCY_MAX_STEP_DELTA:
          sigma_yaw = math.radians(max(float(gps.bearing_accuracy_deg), 0.5))
          meas_var = (sigma_yaw / abs(yr_h2)) ** 2 + 0.025 ** 2
          lat_state.update(tau_hat + delta_tau_yaw, meas_var)

  # ----------------------------------------------------------------------------
  # ESKF 核心單步預測與更新（支援重播呼叫）
  # ----------------------------------------------------------------------------
  @staticmethod
  def _joseph_update(
    x: np.ndarray,
    P: np.ndarray,
    H: np.ndarray,
    residual: np.ndarray,
    R: np.ndarray,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Joseph-form 卡爾曼更新，嚴格維持協方差矩陣對稱正定。"""
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    x_new = x + K @ residual
    I_KH = np.eye(STATE_DIM, dtype=float) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    x_new[IDX_YAW] = wrap_angle(float(x_new[IDX_YAW]))
    x_new[IDX_PITCH] = float(np.clip(x_new[IDX_PITCH], -0.45, 0.45))
    x_new[IDX_V_SCALE] = float(np.clip(x_new[IDX_V_SCALE], WHEEL_SCALE_MIN, WHEEL_SCALE_MAX))
    x_new[IDX_V_OFFSET] = float(np.clip(x_new[IDX_V_OFFSET], WHEEL_OFFSET_MIN, WHEEL_OFFSET_MAX))
    return x_new, P_new

  def _propagate_step(
    self,
    x: np.ndarray,
    P: np.ndarray,
    dt: float,
    v_wheel_signed: float,
    yaw_rate_meas: float,
    pitch_rate_meas: float,
    standstill: bool,
    is_reverse: bool,
    steer_yaw_rate: float | None,
    cam_v_up: float | None,
    cam_pitch_rate: float | None,
    dm_pitch: float | None,
  ) -> tuple[np.ndarray, np.ndarray]:
    """單步 3D ENU 慣導狀態預測 + 內部輔助約束（ZUPT/ZARU、NHC、低速單軌、視覺坡度）。"""
    x = x.copy()
    P = P.copy()

    # 1. 靜止狀態（ZUPT / ZARU）
    if standstill:
      Q_zupt = np.diag([1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-7, 1e-7, 1e-10, 1e-10]) * dt
      P = P + Q_zupt
      H_zaru = np.zeros((2, STATE_DIM), dtype=float)
      H_zaru[0, IDX_BG_Z] = 1.0
      H_zaru[1, IDX_BG_Y] = 1.0
      res_zaru = np.array([yaw_rate_meas - x[IDX_BG_Z], pitch_rate_meas - x[IDX_BG_Y]], dtype=float)
      R_zaru = np.diag([0.005 ** 2, 0.005 ** 2])
      x, P = self._joseph_update(x, P, H_zaru, res_zaru, R_zaru)
      return x, P

    # 2. 行進中：中點積分
    yaw0 = float(x[IDX_YAW])
    pitch0 = float(x[IDX_PITCH])
    bg_z = float(x[IDX_BG_Z])
    bg_y = float(x[IDX_BG_Y])
    s_v = float(x[IDX_V_SCALE])
    b_v = float(x[IDX_V_OFFSET])

    if abs(v_wheel_signed) > 0.1:
      v_true = s_v * v_wheel_signed + (b_v if not is_reverse else -b_v)
    else:
      v_true = 0.0

    eff_pitch_rate = pitch_rate_meas
    if cam_pitch_rate is not None and math.isfinite(cam_pitch_rate):
      eff_pitch_rate = 0.75 * pitch_rate_meas + 0.25 * cam_pitch_rate

    d_yaw = (yaw_rate_meas - bg_z) * dt
    d_pitch = (eff_pitch_rate - bg_y) * dt
    yaw_mid = wrap_angle(yaw0 + 0.5 * d_yaw)
    pitch_mid = float(np.clip(pitch0 + 0.5 * d_pitch, -0.45, 0.45))

    cy, sy = math.cos(yaw_mid), math.sin(yaw_mid)
    cp, sp = math.cos(pitch_mid), math.sin(pitch_mid)

    x[IDX_E] += v_true * cp * sy * dt
    x[IDX_N] += v_true * cp * cy * dt
    x[IDX_U] += v_true * sp * dt
    x[IDX_YAW] = wrap_angle(yaw0 + d_yaw)
    x[IDX_PITCH] = float(np.clip(pitch0 + d_pitch, -0.45, 0.45))

    # 3. 狀態轉移雅可比矩陣 F
    F = np.eye(STATE_DIM, dtype=float)
    F[IDX_E, IDX_YAW] = v_true * cp * cy * dt
    F[IDX_N, IDX_YAW] = -v_true * cp * sy * dt
    F[IDX_E, IDX_PITCH] = -v_true * sp * sy * dt
    F[IDX_N, IDX_PITCH] = -v_true * sp * cy * dt
    F[IDX_U, IDX_PITCH] = v_true * cp * dt
    if abs(v_wheel_signed) > 0.1:
      F[IDX_E, IDX_V_SCALE] = v_wheel_signed * cp * sy * dt
      F[IDX_N, IDX_V_SCALE] = v_wheel_signed * cp * cy * dt
      F[IDX_U, IDX_V_SCALE] = v_wheel_signed * sp * dt
      sign_b = -1.0 if is_reverse else 1.0
      F[IDX_E, IDX_V_OFFSET] = sign_b * cp * sy * dt
      F[IDX_N, IDX_V_OFFSET] = sign_b * cp * cy * dt
      F[IDX_U, IDX_V_OFFSET] = sign_b * sp * dt
    F[IDX_YAW, IDX_BG_Z] = -dt
    F[IDX_PITCH, IDX_BG_Y] = -dt

    # 4. 過程雜訊 Q
    dist_step = abs(v_true) * dt
    q_pos_xy = (0.015 * dist_step) ** 2 + (0.02 * dt) ** 2
    q_pos_u = (0.010 * dist_step) ** 2 + (0.015 * dt) ** 2
    Q = np.diag([
      q_pos_xy,
      q_pos_xy,
      q_pos_u,
      (0.008 * math.sqrt(dt)) ** 2,
      (0.006 * math.sqrt(dt)) ** 2,
      (1e-4 * math.sqrt(dt)) ** 2,
      (1e-4 * math.sqrt(dt)) ** 2,
      (2e-5 * math.sqrt(dt)) ** 2,
      (5e-5 * math.sqrt(dt)) ** 2,
    ]).astype(float)

    P = F @ P @ F.T + Q
    P = 0.5 * (P + P.T)

    # 5. 輔助融合 A：deviceMotion 重力對齊 Pitch
    if dm_pitch is not None and math.isfinite(dm_pitch):
      H_p = np.zeros((1, STATE_DIM), dtype=float)
      H_p[0, IDX_PITCH] = 1.0
      res_p = np.array([wrap_angle(dm_pitch - float(x[IDX_PITCH]))], dtype=float)
      R_p = np.array([[math.radians(1.2) ** 2]], dtype=float)
      x, P = self._joseph_update(x, P, H_p, res_p, R_p)

    # 6. 輔助融合 B：cameraOdometry 垂直速度 -> 等效坡度觀測
    if cam_v_up is not None and math.isfinite(cam_v_up) and abs(v_true) > 3.0:
      cam_pitch = math.asin(float(np.clip(cam_v_up / max(abs(v_true), 1.0), -0.4, 0.4)))
      H_cp = np.zeros((1, STATE_DIM), dtype=float)
      H_cp[0, IDX_PITCH] = 1.0
      res_cp = np.array([wrap_angle(cam_pitch - float(x[IDX_PITCH]))], dtype=float)
      R_cp = np.array([[math.radians(1.5) ** 2]], dtype=float)
      x, P = self._joseph_update(x, P, H_cp, res_cp, R_cp)

    # 7. 輔助融合 C：低速單軌轉向角驗證
    if steer_yaw_rate is not None and math.isfinite(steer_yaw_rate):
      H_st = np.zeros((1, STATE_DIM), dtype=float)
      H_st[0, IDX_BG_Z] = 1.0
      res_st = np.array([(yaw_rate_meas - steer_yaw_rate) - float(x[IDX_BG_Z])], dtype=float)
      R_st = np.array([[0.04 ** 2]], dtype=float)
      x, P = self._joseph_update(x, P, H_st, res_st, R_st)

    return x, P

  # ----------------------------------------------------------------------------
  # 外部呼叫介面：20Hz 預測步驟
  # ----------------------------------------------------------------------------
  def predict(
    self,
    dm: DeviceMotionSample,
    car: CarStateSample,
    cam_odom: CameraOdometrySample | None = None,
  ) -> None:
    """20Hz 主預測步驟（以 deviceMotion 為驅動）。"""
    t = float(dm.t)
    if self.last_predict_t is None:
      self.last_predict_t = t
      return
    dt = t - self.last_predict_t
    self.last_predict_t = t
    if not (MIN_DT < dt < MAX_DT) or not self.initialized:
      return

    if dm.valid:
      w_dev = np.array(dm.angular_velocity_device, dtype=float)
      w_car = self.calib_from_device @ w_dev
      yaw_rate_meas = float(w_car[2])
      pitch_rate_meas = float(w_car[1])
      dm_pitch = float(dm.orientation_ned[1]) if (dm.orientation_ned is not None and len(dm.orientation_ned) >= 2) else None
    else:
      yaw_rate_meas = float(self.x[IDX_BG_Z])
      pitch_rate_meas = float(self.x[IDX_BG_Y])
      dm_pitch = None

    v_wheel_signed, wheel_diff_yaw = self._fuse_wheel_speed(car)
    is_reverse = (car.gear_shifter.lower() == "reverse")
    v_est = float(self.x[IDX_V_SCALE]) * v_wheel_signed + (
      float(self.x[IDX_V_OFFSET]) if not is_reverse else -float(self.x[IDX_V_OFFSET])
    )
    if car.standstill:
      v_est = 0.0

    steer_yaw_rate = self._compute_steer_yaw_rate(v_est, car)
    if steer_yaw_rate is not None and wheel_diff_yaw is not None:
      steer_yaw_rate = 0.6 * steer_yaw_rate + 0.4 * wheel_diff_yaw
    elif steer_yaw_rate is None and wheel_diff_yaw is not None and abs(v_est) < 12.0:
      steer_yaw_rate = wheel_diff_yaw

    cam_v_up: float | None = None
    cam_pitch_rate: float | None = None
    if cam_odom is not None and cam_odom.valid:
      cam_v_up = float(cam_odom.v_up)
      cam_pitch_rate = float(cam_odom.pitch_rate)

    self.x, self.P = self._propagate_step(
      self.x, self.P, dt,
      v_wheel_signed=v_wheel_signed,
      yaw_rate_meas=yaw_rate_meas,
      pitch_rate_meas=pitch_rate_meas,
      standstill=car.standstill,
      is_reverse=is_reverse,
      steer_yaw_rate=steer_yaw_rate,
      cam_v_up=cam_v_up,
      cam_pitch_rate=cam_pitch_rate,
      dm_pitch=dm_pitch,
    )

    yaw_rate_corr = yaw_rate_meas - float(self.x[IDX_BG_Z])
    self._last_speed_mps = v_est
    self._last_yaw_rate_cw = yaw_rate_corr
    self._last_a_ego = float(car.a_ego)
    self._last_standstill = bool(car.standstill)
    self._last_is_reverse = is_reverse
    self._last_v_wheel_raw = abs(v_wheel_signed)

    self.history.append(_HistoryEntry(
      t=t,
      x=self.x.copy(),
      P=self.P.copy(),
      dt=dt,
      v_wheel_signed=v_wheel_signed,
      v_est_signed=v_est,
      a_ego=float(car.a_ego),
      yaw_rate_meas=yaw_rate_meas,
      yaw_rate_corr=yaw_rate_corr,
      pitch_rate_meas=pitch_rate_meas,
      standstill=car.standstill,
      is_reverse=is_reverse,
      steer_yaw_rate=steer_yaw_rate,
      cam_v_up=cam_v_up,
      cam_pitch_rate=cam_pitch_rate,
      dm_pitch=dm_pitch,
    ))

    self.alt_history.append((t, float(self.x[IDX_U])))
    while self.alt_history and (t - self.alt_history[0][0]) > ALT_HISTORY_WINDOW_SEC:
      self.alt_history.popleft()

    # 定期持久化 liveOffset 與 liveLatency
    self.save_live_params(force=False, current_t=t)

  # ----------------------------------------------------------------------------
  # 外部呼叫介面：GPS 延遲補償更新 + liveLatency 與 liveOffset 線上學習
  # ----------------------------------------------------------------------------
  def _apply_gps_to_state(
    self,
    x: np.ndarray,
    P: np.ndarray,
    gps: GpsMeasurement,
    h_acc: float,
    v_acc: float,
    allow_live_offset: bool,
    hist_entry: _HistoryEntry | None = None,
  ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """對指定歷史時刻的狀態 (x, P) 執行 GPS 位置、海拔、航向與輪速 liveOffset 更新。"""
    assert self.enu_frame is not None
    gps_enu = self.enu_frame.geodetic_to_enu(gps.lat, gps.lon, gps.alt)
    innov_xy = gps_enu[:2] - x[:2]
    dist_2d = float(math.hypot(innov_xy[0], innov_xy[1]))

    pos_var_r = max(h_acc, 0.05) ** 2
    H_xy = np.zeros((2, STATE_DIM), dtype=float)
    H_xy[0, IDX_E] = 1.0
    H_xy[1, IDX_N] = 1.0
    R_xy = np.diag([pos_var_r, pos_var_r])

    S_xy = H_xy @ P @ H_xy.T + R_xy
    maha_sq = float(innov_xy.T @ np.linalg.inv(S_xy) @ innov_xy)
    if maha_sq > MAHALANOBIS_GATE_2D and dist_2d > 8.0:
      return x, P, False, False

    x, P = self._joseph_update(x, P, H_xy, innov_xy, R_xy)

    if math.isfinite(gps.alt) and 0.0 < v_acc < 100.0:
      H_u = np.zeros((1, STATE_DIM), dtype=float)
      H_u[0, IDX_U] = 1.0
      R_u = np.array([[(1.5 * max(v_acc, 0.2)) ** 2]], dtype=float)
      res_u = np.array([float(gps_enu[2] - x[IDX_U])], dtype=float)
      if abs(res_u[0]) < max(3.0 * math.sqrt(float(P[IDX_U, IDX_U] + R_u[0, 0])), 15.0):
        x, P = self._joseph_update(x, P, H_u, res_u, R_u)

    # 優先使用延遲對齊時刻 (t - latency) 的車輛運動量，避免延遲造成速度／轉彎條件錯位
    if hist_entry is not None:
      was_standstill = hist_entry.standstill
      was_reverse = hist_entry.is_reverse
      v_wheel_raw = abs(hist_entry.v_wheel_signed)
      yaw_rate_ref = hist_entry.yaw_rate_corr
      a_ego_ref = hist_entry.a_ego
    else:
      was_standstill = self._last_standstill
      was_reverse = self._last_is_reverse
      v_wheel_raw = self._last_v_wheel_raw
      yaw_rate_ref = self._last_yaw_rate_cw
      a_ego_ref = self._last_a_ego

    bearing_ok = (
      math.isfinite(gps.bearing_deg)
      and math.isfinite(gps.speed)
      and math.isfinite(gps.bearing_accuracy_deg)
      and gps.speed > 5.0
      and 0.0 < gps.bearing_accuracy_deg < 10.0
      and not was_reverse
    )
    if bearing_ok:
      bearing_rad = wrap_angle(math.radians(gps.bearing_deg))
      head_r = math.radians(max(gps.bearing_accuracy_deg, 0.5)) ** 2
      if not self.heading_initialized:
        x[IDX_YAW] = bearing_rad
        P[IDX_YAW, IDX_YAW] = head_r
        self.heading_initialized = True
      else:
        H_y = np.zeros((1, STATE_DIM), dtype=float)
        H_y[0, IDX_YAW] = 1.0
        res_y = np.array([wrap_angle(bearing_rad - float(x[IDX_YAW]))], dtype=float)
        R_y = np.array([[head_r]], dtype=float)
        x, P = self._joseph_update(x, P, H_y, res_y, R_y)

    # 輪速 liveOffset 線上校準（僅在直線穩速學習，與 liveLatency 加減速／轉彎互斥）
    live_offset_updated = False
    if (
      allow_live_offset
      and math.isfinite(gps.speed)
      and math.isfinite(gps.speed_accuracy)
      and 0.0 < gps.speed_accuracy <= LIVE_OFFSET_MAX_SPD_ACC
      and h_acc <= LIVE_OFFSET_MAX_GPS_ACC
      and not was_standstill
      and not was_reverse
      and v_wheel_raw >= LIVE_OFFSET_MIN_SPEED
      and abs(yaw_rate_ref) <= LIVE_OFFSET_MAX_YAW_RATE
      and abs(a_ego_ref) <= LIVE_OFFSET_MAX_ACCEL
    ):
      v_w = v_wheel_raw
      pred_speed = float(x[IDX_V_SCALE]) * v_w + float(x[IDX_V_OFFSET])
      res_spd = np.array([float(gps.speed) - pred_speed], dtype=float)
      if abs(res_spd[0]) < 0.15 * v_w:
        H_spd = np.zeros((1, STATE_DIM), dtype=float)
        H_spd[0, IDX_V_SCALE] = v_w
        H_spd[0, IDX_V_OFFSET] = 1.0
        R_spd = np.array([[(max(gps.speed_accuracy, 0.15) * 2.0) ** 2]], dtype=float)
        x, P = self._joseph_update(x, P, H_spd, res_spd, R_spd)
        live_offset_updated = True

    return x, P, True, live_offset_updated

  def update_gps(self, gps: GpsMeasurement) -> bool:
    """處理 GNSS 觀測資料（含 liveLatency 自動學習、延遲回溯重播與離群值剔除）。"""
    h_acc = gps.horizontal_accuracy
    if not (math.isfinite(h_acc) and h_acc > 0.0):
      if math.isfinite(gps.vertical_accuracy) and gps.vertical_accuracy > 0.0:
        h_acc = math.sqrt(3.0) * gps.vertical_accuracy
      else:
        return False
    v_acc = gps.vertical_accuracy if (math.isfinite(gps.vertical_accuracy) and gps.vertical_accuracy > 0.0) else 2.0 * h_acc

    if not gps.has_fix or not (0.0 < h_acc < 1500.0):
      return False
    if not (math.isfinite(gps.lat) and math.isfinite(gps.lon)):
      return False
    if abs(gps.lat) > 90.0 or abs(gps.lon) > 180.0:
      return False

    self._active_gps_source = gps.source
    lat_state = self.get_latency_state(gps.source)

    # 1. 尚未初始化時，建立 ENU 原點並初始化狀態
    if not self.initialized or self.enu_frame is None:
      alt0 = float(gps.alt) if math.isfinite(gps.alt) else 0.0
      self.enu_frame = LocalENUFrame(gps.lat, gps.lon, alt0)
      self.x[IDX_E] = 0.0
      self.x[IDX_N] = 0.0
      self.x[IDX_U] = 0.0
      self.P[IDX_E, IDX_E] = h_acc ** 2
      self.P[IDX_N, IDX_N] = h_acc ** 2
      self.P[IDX_U, IDX_U] = v_acc ** 2
      if math.isfinite(gps.bearing_deg) and math.isfinite(gps.speed) and gps.speed > 5.0:
        b_acc = gps.bearing_accuracy_deg if (math.isfinite(gps.bearing_accuracy_deg) and gps.bearing_accuracy_deg > 0.0) else 10.0
        self.x[IDX_YAW] = wrap_angle(math.radians(gps.bearing_deg))
        self.P[IDX_YAW, IDX_YAW] = math.radians(b_acc) ** 2
        self.heading_initialized = True
      self.initialized = True
      self.last_gps_t = float(gps.t)
      self.gps_rejects = 0
      self.history.clear()
      self.alt_history.clear()
      return True

    hist_list = list(self.history)

    # 2. 線上學習 GPS 延遲 liveLatency（若呼叫端未強制覆寫固定延遲）
    if gps.latency is None:
      self._learn_gps_latency(hist_list, gps, h_acc, lat_state)
      latency = lat_state.latency_sec
    else:
      latency = float(gps.latency)

    target_t = float(gps.t) - latency

    # 3. 尋找 Ring Buffer 中最接近 t - latency 的歷史索引
    match_idx: int | None = None
    for i in range(len(hist_list) - 1, -1, -1):
      if hist_list[i].t <= target_t:
        match_idx = i
        break

    matched_entry = hist_list[match_idx] if match_idx is not None else None
    if matched_entry is not None:
      x_then = matched_entry.x.copy()
      P_then = matched_entry.P.copy()
    else:
      x_then = self.x.copy()
      P_then = self.P.copy()

    # 4. 檢查是否需要大誤差強制重置
    gps_enu = self.enu_frame.geodetic_to_enu(gps.lat, gps.lon, gps.alt if math.isfinite(gps.alt) else float(x_then[IDX_U]))
    dist_2d = float(math.hypot(gps_enu[0] - x_then[IDX_E], gps_enu[1] - x_then[IDX_N]))
    # 記錄本次延遲對齊後的實際 2D 定位殘差（供 GpsLocationIns.positionError 輸出）
    self._last_position_error_m = dist_2d
    if dist_2d > RESET_DISTANCE_M or self.gps_rejects >= MAX_GPS_REJECTS:
      if math.hypot(gps_enu[0], gps_enu[1]) > 50_000.0:
        self.enu_frame = LocalENUFrame(gps.lat, gps.lon, gps.alt if math.isfinite(gps.alt) else 0.0)
        gps_enu = np.zeros(3, dtype=float)
      x_then[IDX_E], x_then[IDX_N], x_then[IDX_U] = gps_enu[0], gps_enu[1], gps_enu[2]
      P_then[IDX_E, IDX_E] = h_acc ** 2
      P_then[IDX_N, IDX_N] = h_acc ** 2
      P_then[IDX_U, IDX_U] = v_acc ** 2
      if math.isfinite(gps.bearing_deg) and math.isfinite(gps.speed) and gps.speed > 5.0:
        b_acc = gps.bearing_accuracy_deg if (math.isfinite(gps.bearing_accuracy_deg) and gps.bearing_accuracy_deg > 0.0) else 10.0
        x_then[IDX_YAW] = wrap_angle(math.radians(gps.bearing_deg))
        P_then[IDX_YAW, IDX_YAW] = math.radians(b_acc) ** 2
        self.heading_initialized = True
      self.gps_rejects = 0
      accepted = True
      live_offset_updated = False
    else:
      x_then, P_then, accepted, live_offset_updated = self._apply_gps_to_state(
        x_then, P_then, gps, h_acc=h_acc, v_acc=v_acc, allow_live_offset=True, hist_entry=matched_entry
      )
      if not accepted:
        self.gps_rejects += 1
        return False
      self.gps_rejects = 0

    if live_offset_updated:
      self.live_offset_samples += 1

    # 5. 重播（Re-propagate）至現在時刻
    if match_idx is not None:
      hist_list[match_idx].x = x_then.copy()
      hist_list[match_idx].P = P_then.copy()
      x_cur, P_cur = x_then, P_then
      for j in range(match_idx + 1, len(hist_list)):
        entry = hist_list[j]
        x_cur, P_cur = self._propagate_step(
          x_cur, P_cur,
          dt=entry.dt,
          v_wheel_signed=entry.v_wheel_signed,
          yaw_rate_meas=entry.yaw_rate_meas,
          pitch_rate_meas=entry.pitch_rate_meas,
          standstill=entry.standstill,
          is_reverse=entry.is_reverse,
          steer_yaw_rate=entry.steer_yaw_rate,
          cam_v_up=entry.cam_v_up,
          cam_pitch_rate=entry.cam_pitch_rate,
          dm_pitch=entry.dm_pitch,
        )
        entry.x = x_cur.copy()
        entry.P = P_cur.copy()
      self.x, self.P = x_cur, P_cur
    else:
      self.x, self.P = x_then, P_then

    self.last_gps_t = float(gps.t)
    return accepted

  # ----------------------------------------------------------------------------
  # 輸出介面
  # ----------------------------------------------------------------------------
  def get_state(self, current_t: float | None = None) -> FusedGpsInsState:
    """取得目前 3D 融合定位與高架／並行路、liveOffset、liveLatency 輸出。"""
    t = current_t if current_t is not None else (self.last_predict_t or 0.0)
    lat_st = self.get_latency_state(self._active_gps_source)
    if not self.initialized or self.enu_frame is None:
      return FusedGpsInsState(
        t=t, valid=False, gps_ok=False, gps_dropout_sec=math.inf,
        lat=math.nan, lon=math.nan, alt=math.nan,
        enu_e=math.nan, enu_n=math.nan, enu_u=math.nan,
        speed_mps=0.0, heading_deg=math.nan, pitch_deg=0.0,
        horizontal_std_m=math.inf, vertical_std_m=math.inf, heading_std_deg=math.inf,
        delta_alt_15s_m=0.0, road_grade_pct=0.0,
        wheel_speed_scale=float(self.x[IDX_V_SCALE]),
        wheel_speed_offset=float(self.x[IDX_V_OFFSET]),
        live_offset_samples=self.live_offset_samples,
        gps_latency_sec=lat_st.latency_sec,
        live_latency_samples=lat_st.samples,
        position_error_m=math.nan,
      )

    lat, lon, alt = self.enu_frame.enu_to_geodetic(self.x[:3])
    h_std = float(math.sqrt(max(self.P[IDX_E, IDX_E] + self.P[IDX_N, IDX_N], 0.0) * 0.5))
    v_std = float(math.sqrt(max(self.P[IDX_U, IDX_U], 0.0)))
    yaw_std_deg = math.degrees(math.sqrt(max(self.P[IDX_YAW, IDX_YAW], 0.0)))

    gps_dropout = (t - self.last_gps_t) if self.last_gps_t is not None else math.inf
    gps_ok = gps_dropout < GPS_TIMEOUT_SEC
    valid = self.initialized and self.heading_initialized and (h_std < MAX_VALID_POS_STD_M)

    delta_alt_15s = float(self.x[IDX_U] - self.alt_history[0][1]) if self.alt_history else 0.0
    road_grade_pct = math.tan(float(self.x[IDX_PITCH])) * 100.0

    return FusedGpsInsState(
      t=t,
      valid=valid,
      gps_ok=gps_ok,
      gps_dropout_sec=float(max(0.0, gps_dropout)) if math.isfinite(gps_dropout) else math.inf,
      lat=lat,
      lon=lon,
      alt=alt,
      enu_e=float(self.x[IDX_E]),
      enu_n=float(self.x[IDX_N]),
      enu_u=float(self.x[IDX_U]),
      speed_mps=float(self._last_speed_mps),
      heading_deg=math.degrees(float(self.x[IDX_YAW])) % 360.0,
      pitch_deg=math.degrees(float(self.x[IDX_PITCH])),
      horizontal_std_m=h_std,
      vertical_std_m=v_std,
      heading_std_deg=yaw_std_deg,
      delta_alt_15s_m=delta_alt_15s,
      road_grade_pct=road_grade_pct,
      wheel_speed_scale=float(self.x[IDX_V_SCALE]),
      wheel_speed_offset=float(self.x[IDX_V_OFFSET]),
      live_offset_samples=self.live_offset_samples,
      gps_latency_sec=lat_st.latency_sec,
      live_latency_samples=lat_st.samples,
      position_error_m=self._last_position_error_m,
    )


# ==============================================================================
# openpilot Cereal Daemon 主程式（20Hz 訂閱感測器並發佈新的 gpsLocationIns）
# ==============================================================================
def _run() -> None:
  """
  上車執行模式（20Hz）：
  - 訂閱：deviceMotion（poll 驅動）、carState、extrinsicsCalibration、vehicleParameters、
          cameraOdometry 以及系統選用的 GPS 服務（gpsLocation / gpsLocationExternal）。
  - 發佈：新的 Cereal 訊息 `gpsLocationIns`（需於 cereal/log.capnp 與 services.py 註冊）。
  - 持久化：直接透過 openpilot Params 儲存 liveOffset 與 liveLatency。
  """

  params = Params()
  gps_service = get_gps_location_service(params)

  # 嘗試從 CarParams 讀取軸距（wheelbase）
  veh_params = VehicleParamsSample()
  cp_bytes = params.get("CarParams")
  if cp_bytes:
    try:
      cp = messaging.log_from_bytes(cp_bytes, car.CarParams)
      if cp.wheelbase > 1.0:
        veh_params.wheelbase = float(cp.wheelbase)
    except Exception:
      pass

  sm = messaging.SubMaster(
    [
      "deviceMotion",
      "carState",
      "extrinsicsCalibration",
      "vehicleParameters",
      "cameraOdometry",
      gps_service,
    ],
    poll="deviceMotion",
  )
  pm = messaging.PubMaster(['gpsLocationIns'])
  fuser = GpsInsFuser(params_backend=params, vehicle_params=veh_params)

  latest_cam: CameraOdometrySample | None = None

  while True:
    sm.update()
    t = sm.logMonoTime["deviceMotion"] * 1e-9

    # 1. 更新外參歐拉角（extrinsicsCalibration）
    if sm.updated["extrinsicsCalibration"]:
      rpy = list(sm["extrinsicsCalibration"].rpyCalib)
      if len(rpy) == 3:
        fuser.update_extrinsics((float(rpy[0]), float(rpy[1]), float(rpy[2])))

    # 2. 更新線上車輛參數（vehicleParameters：steerRatio / angleOffsetDeg）
    if sm.updated["vehicleParameters"]:
      vp = sm["vehicleParameters"]
      fuser.update_vehicle_params(
        steer_ratio=float(vp.steerRatio),
        angle_offset_deg=float(vp.angleOffsetDeg),
      )

    # 3. 更新視覺里程計（cameraOdometry，來自 modelV2）
    if sm.updated["cameraOdometry"] and sm.valid["cameraOdometry"]:
      co = sm["cameraOdometry"]
      trans = list(co.trans)
      rot = list(co.rot)
      if len(trans) >= 3 and len(rot) >= 3:
        tc = fuser.calib_from_device @ np.array(trans[:3], dtype=float)
        rc = fuser.calib_from_device @ np.array(rot[:3], dtype=float)
        latest_cam = CameraOdometrySample(
          t=sm.logMonoTime["cameraOdometry"] * 1e-9,
          v_forward=float(tc[0]),
          v_up=-float(tc[2]),
          pitch_rate=float(rc[1]),
          yaw_rate_cw=float(rc[2]),
          valid=True,
        )
    elif not sm.valid["cameraOdometry"]:
      latest_cam = None

    # 4. 更新 GPS（交由 liveLatency 自動學習與延遲回溯重播）
    gps_raw = sm[gps_service]
    gps_t = sm.logMonoTime[gps_service] * 1e-9
    if sm.updated[gps_service] and sm.valid[gps_service]:
      fuser.update_gps(GpsMeasurement(
        t=gps_t,
        lat=float(gps_raw.latitude),
        lon=float(gps_raw.longitude),
        alt=float(gps_raw.altitude),
        bearing_deg=float(gps_raw.bearingDeg),
        speed=float(gps_raw.speed),
        horizontal_accuracy=float(gps_raw.horizontalAccuracy),
        vertical_accuracy=float(gps_raw.verticalAccuracy),
        bearing_accuracy_deg=float(gps_raw.bearingAccuracyDeg),
        speed_accuracy=float(gps_raw.speedAccuracy),
        has_fix=bool(gps_raw.hasFix),
        source=gps_service,
      ))

    # 5. 20Hz 慣導預測步驟
    cs = sm["carState"]
    ws = cs.wheelSpeeds
    wheel_tuple = (float(ws.fl), float(ws.fr), float(ws.rl), float(ws.rr)) if ws is not None else None
    car_sample = CarStateSample(
      t=t,
      v_ego=float(cs.vEgo),
      wheel_speeds=wheel_tuple,
      standstill=bool(cs.standstill),
      gear_shifter=str(cs.gearShifter),
      steering_angle_deg=float(cs.steeringAngleDeg),
      a_ego=float(cs.aEgo),
    )

    dm_raw = sm["deviceMotion"]
    w = dm_raw.angularVelocityDevice
    o = dm_raw.orientationNED
    orient = None
    if o.valid and math.isfinite(o.x) and math.isfinite(o.y) and math.isfinite(o.z):
      orient = fuser.car_orientation_ned((float(o.x), float(o.y), float(o.z)))
    dm_sample = DeviceMotionSample(
      t=t,
      angular_velocity_device=(float(w.x), float(w.y), float(w.z)),
      orientation_ned=orient,
      valid=bool(sm.valid["deviceMotion"]),
    )
    fuser.predict(dm_sample, car_sample, cam_odom=latest_cam)

    # 6. 組裝並發佈新的 Cereal 訊息 `gpsLocationIns`
    st = fuser.get_state(t)
    gps_ok = bool(gps_raw.hasFix) and (t - gps_t) < GPS_TIMEOUT_SEC
    msg = messaging.new_message('gpsLocationIns')
    msg.valid = bool(st.valid or gps_ok)
    out = msg.gpsLocationIns
    out.gpsOK = gps_ok
    out.fused = st.valid
    out.gpsDropoutSec = float(st.gps_dropout_sec) if math.isfinite(st.gps_dropout_sec) else -1.0
    out.gpsLatencySec = float(st.gps_latency_sec)
    out.wheelSpeedScale = float(st.wheel_speed_scale)
    out.wheelSpeedOffset = float(st.wheel_speed_offset)
    out.positionError = float(st.position_error_m) if math.isfinite(st.position_error_m) else -1.0

    if st.valid:
      out.hasFix = True
      out.latitude = float(st.lat)
      out.longitude = float(st.lon)
      out.altitude = float(st.alt)
      out.speed = float(st.speed_mps)
      out.bearingDeg = float(st.heading_deg)
      out.pitchDeg = float(st.pitch_deg)
      out.horizontalAccuracy = float(st.horizontal_std_m)
      out.verticalAccuracy = float(st.vertical_std_m)
      out.bearingAccuracyDeg = float(st.heading_std_deg)
      out.deltaAlt15s = float(st.delta_alt_15s_m)
      out.roadGradePct = float(st.road_grade_pct)
    elif gps_ok:
      out.hasFix = True
      out.latitude = float(gps_raw.latitude)
      out.longitude = float(gps_raw.longitude)
      out.altitude = float(gps_raw.altitude)
      out.speed = float(gps_raw.speed)
      out.bearingDeg = float(gps_raw.bearingDeg)
      out.pitchDeg = 0.0
      out.horizontalAccuracy = float(gps_raw.horizontalAccuracy)
      out.verticalAccuracy = float(gps_raw.verticalAccuracy)
      out.bearingAccuracyDeg = float(gps_raw.bearingAccuracyDeg)
      out.deltaAlt15s = 0.0
      out.roadGradePct = 0.0

    pm.send('gpsLocationIns', msg)


def main() -> None:
  # dp - manager 不會重啟結束的程式，例外時記錄後重來（濾波器重新初始化）
  import time
  from openpilot.common.swaglog import cloudlog
  while True:
    try:
      _run()
    except Exception:
      cloudlog.exception("gps_ins_fuser: restarting")
      time.sleep(5)


if __name__ == "__main__":
  main()
