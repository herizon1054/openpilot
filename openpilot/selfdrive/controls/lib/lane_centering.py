# =====================================================================
# openpilot 車道置中輔助 (Lane Centering Assist) 核心演算法
# =====================================================================
# 本檔案原移植自 StarPilot，現參考 sunnypilot 的 Blendful 核心演算法
# （sunnypilot/modeld_v2/blendful.py）進行重構優化，以解決高速巡航與
# 彎道時方向盤左右晃動（hunting / oscillation）的問題。
#
# 主要改進（對照原 StarPilot 單點誤差版）：
#   1. 多點加權最小平方法曲率擬合（[0.5L, 1.5L]，L = max(1.5 * v_ego, 10m)）：
#      - 取代原本單點 lookahead（1.0s 且上限 35m），高速前視距離更長，
#        相位餘裕更大，並以反變異數權重平均整段視窗，抑制單點雜訊。
#      - 參考軌跡改為混合「model_curvature 拋物線 (70%~50%) + model plan (30%~50%)」，
#        避免 100% 拿 plan_y 跟車道中心相減造成與實際執行的 model_curvature
#        相位打架。
#   2. 速度正規化非對稱橫向加加速度（lateral jerk）限制 + 直線額外平滑：
#      - 原本固定時間常數平滑在高速時因 a_lat = k * v² 放大，左右反轉容易
#        產生明顯方向盤擺動。
#      - 現比照 Blendful：建立修正量限制在 0.5 m/s³（隨 1/v² 自動縮放），
#        回零釋放為 2.0 m/s³（防過衝），且跨零反轉時強制切回 0.5 m/s³，
#        徹底消除左右乒乓拉扯。
#      - 直線（|k|*v² <= 0.18 m/s²）疊加 0.5s 低通平滑；彎道（>= 0.53 m/s²）
#        平滑降到 0.20s（因 dp1.0_crazy 在 100Hz controlsd 執行且
#        LAT_SMOOTH_SECONDS = 0.0，保留 0.20s 下限可消除 20Hz modelV2 步階尖峰，
#        同時維持俐落過彎反應）。
#   3. 連續車道線信心濾波與單線延續：
#      - 取代原本 prob < 0.6 / std > 0.3 的二元斷崖開關，使用快慢濾波機率、
#        連續 std 權重與動態車道寬度估計（10s 低通），高速虛線閃爍或單線暫失時
#        不再反覆開關抖動；信任度下降時鎖住 dk 不得放大，回升時以 1.5s 緩慢恢復。
#   4. 以公尺為單位的避讓偵測（usual_offset / swerve / away / going_around）與
#      彎道內切判斷（inside_curve），取代原本高速失效的曲率跳動門檻與非單調
#      e2e_authority 折抵曲線：
#      - 學習模型在車道內的慣用偏移（10s 低通，避讓中放慢至 20s）；僅當模型
#        主動規劃「比目前車身更偏離慣用位置」時才判定為避讓並讓出，不再於正常
#        高速巡航時因 0.15m 死區與 path_std 雜訊造成 5 倍增益跳動。
#      - dp_lane_centering_e2e_authority（UI 0~100%，預設 80%）同時控制兩件事：
#        (a) 平常巡航時的置中力道縮放：0% = 100% 完整 Blendful 力道，隨百分比
#            線性放柔至 100% = 30% 輕度輔助（僅依使用者設定與車速斜坡決定，不吃
#            逐幀 path_std 雜訊，避免增益跳動晃動）；
#        (b) 模型主動避讓／彎道內切時的覆蓋上限：搭配濾波後的模型路徑信心度，
#            100% 可完全讓給 E2E 模型，0% 則完全不讓出。
#
# 【Claude 審查修正 2026-12-21】目標曲率計算改成「每張新 modelV2 才算一次」：
#   _compute_target()（多點擬合、polyfit、內插）原本在 100Hz controlsd 每幀都跑，
#   但 modelV2 只有 20Hz，同一張模型資料被重算 5 次；PC 上一次 update 約 0.2ms，
#   comma 上估計會吃掉 controlsd 每幀預算的數 %。現在只在 modelV2.frameId 改變時
#   重算，內部濾波器改用「兩次計算之間實際經過的時間」當 dt（20Hz 時 = 0.05s，
#   與 sunnypilot Blendful 在 modeld 以 DT_MDL 執行的做法一致），因此行為等價。
#   平滑與 jerk 限制仍在 100Hz 執行。沒有 frameId 的輸入（單元測試的假資料）維持
#   每幀重算、dt = DT_CTRL，行為與 4487a3c 完全相同。
#   還原：把 _MODEL_FRAME_CACHE 設成 False，即回到 4487a3c 的每幀重算。
#
# dplcc 專屬的 dp_ 參數讀取、啟用條件等 glue 邏輯，請見：
#   dragonpilot/selfdrive/controls/lib/lat_lane_centering.py
# =====================================================================
from openpilot.cereal import log
import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_CTRL


_KPH_TO_MS = 1.0 / 3.6

_MIN_V_EGO = 30.0 * _KPH_TO_MS  # 30 km/h（避開低速 LatControlTorque 高 KP 區間）

# Blendful 幾何與車道寬度參數
_LANE_WIDTH_DEFAULT = 3.6  # m
_LANE_WIDTH_CLIP = (2.6, 4.5)  # m（相容台灣窄車道 2.6m 起）
_LANE_WIDTH_TRUST_MIN = (2.2, 2.6)  # m，低於 2.6m 平滑降權至 2.2m 歸零
_LANE_WIDTH_TRUST_MAX = (4.8, 5.5)  # m，高於 4.8m（匝道分流/寬口）平滑降權至 5.5m 歸零
_LOOKAHEAD_TIME = 1.5  # s
_MIN_LOOKAHEAD = 10.0  # m
_LINE_STD = (0.2, 0.6)  # m，線性降權區間
_POINT_STD = 0.1  # m
_YIELD = (0.2, 0.45)  # m，模型主動偏離慣用位置時的讓出區間

# 偏移量安全限縮（由 dp_lane_centering._LANE_CENTER_OFFSET 傳入）
_MAX_OFFSET = 0.3
_MIN_CENTER_TO_LINE = 1.1
_VISUAL_CORRECTION_EPSILON = 1e-6

# 濾波與速度正規化加加速度限制（對應 100Hz controlsd）
_SMOOTH_LAT_ACCEL_BP = (0.18, 0.53)  # m/s^2
_SMOOTH_TAU_RANGE = (0.5, 0.20)  # s（直線 0.5s 強濾波，彎道保底 0.20s 抑 20Hz 步階雜訊）
_BUILD_JERK = 0.5  # m/s^3，建立修正量與跨零反轉時的橫向加加速度上限
_RELEASE_JERK = 2.0  # m/s^3，回零釋放時的橫向加加速度上限（4 倍快釋放防過衝）
_FADE_RELEASE_JERK = 0.5  # m/s^3，淡出（方向燈/低速/資料失效）時的釋放上限
_TRUST_RECOVERY_TAU = 1.5  # s，信任度回升時間常數

# E2E 路徑信心度、低速覆蓋斜坡與巡航置中力道縮放（對應 UI dp_lane_centering_e2e_authority）
_E2E_CONFIDENCE_RAMP_START = 0.25
_E2E_MAX_PATH_STD = 0.35
_E2E_PATH_STD_TAU = 0.3
_E2E_SPEED_RAMP_START_MS = 0.0 * _KPH_TO_MS
_E2E_SPEED_RAMP_END_MS = 60.0 * _KPH_TO_MS
_CRUISE_AUTHORITY_MAX_REDUCTION = 0.70  # e2e_authority=100% 時巡航置中力道縮至 30%，0% 時為 100%

# 【Claude 審查修正】只在新 modelV2 才重算目標（見檔頭說明）；False = 回到 4487a3c 每幀重算
_MODEL_FRAME_CACHE = True
_MAX_TARGET_DT = 0.25  # s，兩次目標計算之間 dt 上限（掉幀時避免濾波器一步跳太多）


class LaneCenteringController:
  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self._lane_width = FirstOrderFilter(_LANE_WIDTH_DEFAULT, 10.0, DT_CTRL, initialized=False)
    self._line_gone = FirstOrderFilter(np.zeros(2), 2.0, DT_CTRL)
    self._line_probs_slow = FirstOrderFilter(np.zeros(2), 3.0, DT_CTRL)
    self._line_probs = FirstOrderFilter(np.zeros(2), 0.5, DT_CTRL)
    self._usual_offset = FirstOrderFilter(0.0, 10.0, DT_CTRL, initialized=False)
    self._path_std = FirstOrderFilter(0.0, _E2E_PATH_STD_TAU, DT_CTRL, initialized=False)
    self._going_around = False
    self._since_turning = 0.0
    self._trust = 0.0
    self._line_trust = 0.0
    self._dk = 0.0
    self._l_prob = 0.0
    self._r_prob = 0.0
    self._smooth = 0.0
    self._correction = 0.0
    # 【Claude 審查修正】新 modelV2 才重算目標的快取狀態
    self._target_dt = DT_CTRL
    self._frame_key = None
    self._cached_target = None
    self._calls_since_target = 0

  @property
  def trust(self) -> float:
    return float(self._trust)

  @property
  def going_around(self) -> bool:
    return bool(self._going_around)

  @property
  def correction(self) -> float:
    return float(self._correction)

  @property
  def lane_width(self) -> float:
    return float(self._lane_width.x)

  def _clear_tracking_state(self) -> None:
    self._trust = 0.0
    self._line_trust = 0.0
    self._l_prob = 0.0
    self._r_prob = 0.0
    self._usual_offset.initialized = False
    self._lane_width.initialized = False
    self._path_std.initialized = False
    self._going_around = False
    self._frame_key = None
    self._cached_target = None
    self._calls_since_target = 0

  def update(self, model_curvature, model_v2, v_ego, enabled, offset, e2e_authority, lat_active, model_valid,
             pause_on_signal=False, turn_signal_active=False, driver_override=False) -> float:
    model_curvature = float(model_curvature)

    try:
      v_ego = float(v_ego)
      offset = float(offset)
      e2e_authority = float(e2e_authority)
    except (TypeError, ValueError):
      self.reset()
      return model_curvature

    if not np.isfinite([model_curvature, v_ego, offset, e2e_authority]).all():
      self.reset()
      return model_curvature

    if not model_valid or not enabled or not lat_active or driver_override:
      self.reset()
      return model_curvature

    try:
      if model_v2.meta.laneChangeState != log.LaneChangeState.off:
        self.reset()
        return model_curvature
    except (AttributeError, TypeError, ValueError):
      self.reset()
      return model_curvature

    fading = (v_ego < _MIN_V_EGO) or (pause_on_signal and turn_signal_active)
    if fading:
      self._clear_tracking_state()
      target = 0.0
    else:
      valid, target = self._target_for_frame(
        model_v2,
        v_ego,
        model_curvature,
        float(np.clip(offset, -_MAX_OFFSET, _MAX_OFFSET)),
        float(np.clip(e2e_authority, 0.0, 1.0)),
      )
      if not valid:
        fading = True
        self._clear_tracking_state()
        target = 0.0

    # 直線段（低橫向加速度）加強平滑，彎道保留 0.20s 下限以過濾 20Hz 步階雜訊
    lat_accel = abs(model_curvature) * v_ego ** 2
    smooth_tau = float(np.interp(lat_accel, _SMOOTH_LAT_ACCEL_BP, _SMOOTH_TAU_RANGE))
    self._smooth = self._smooth + (target - self._smooth) * DT_CTRL / (DT_CTRL + smooth_tau)

    # 速度正規化非對稱加加速度限制：建立與跨零反轉限 0.5 m/s³，回零釋放 2.0 m/s³
    v_sq = max(v_ego, 1.0) ** 2
    build = (_BUILD_JERK / v_sq) * DT_CTRL
    release = ((_FADE_RELEASE_JERK if fading else _RELEASE_JERK) / v_sq) * DT_CTRL
    k = self._correction
    low = max(k - release, -build) if k > 0.0 else k - build
    high = min(k + release, build) if k < 0.0 else k + build
    self._correction = float(np.clip(self._smooth, low, high))
    return model_curvature + self._correction

  @staticmethod
  def _model_frame_key(model_v2):
    # 真正的 modelV2（capnp）一定有 frameId；單元測試的 SimpleNamespace 沒有 → None = 每幀重算
    frame_id = getattr(model_v2, 'frameId', None)
    if isinstance(frame_id, (int, np.integer)) and not isinstance(frame_id, bool):
      return (int(frame_id), id(model_v2))
    return None

  def _target_for_frame(self, model_v2, v_ego: float, model_curvature: float,
                        offset: float, e2e_authority: float) -> tuple[bool, float]:
    # 【Claude 審查修正】同一張 modelV2 只算一次目標；濾波 dt = 兩次計算之間實際經過時間
    self._calls_since_target += 1
    key = self._model_frame_key(model_v2) if _MODEL_FRAME_CACHE else None
    if key is not None and key == self._frame_key and self._cached_target is not None:
      return self._cached_target
    self._target_dt = float(np.clip(self._calls_since_target * DT_CTRL, DT_CTRL, _MAX_TARGET_DT))
    self._calls_since_target = 0
    result = self._compute_target(model_v2, v_ego, model_curvature, offset, e2e_authority)
    self._frame_key = key
    self._cached_target = result if key is not None else None
    return result

  def _tick(self, f: FirstOrderFilter, rc: float, x):
    f.dt = self._target_dt
    f.update_alpha(rc)
    return f.update(x)

  @staticmethod
  def _valid_path(x: np.ndarray, y: np.ndarray) -> bool:
    return x.size >= 3 and x.size == y.size and bool(np.isfinite(x).all()) and bool(np.isfinite(y).all()) and bool(np.all(np.diff(x) > 0))

  @staticmethod
  def _extract_inputs(model_v2, v_ego: float):
    lane_lines = model_v2.laneLines
    raw_probs = np.asarray(model_v2.laneLineProbs, dtype=float)
    raw_stds = np.asarray(model_v2.laneLineStds, dtype=float)
    if len(lane_lines) < 3 or raw_probs.size < 3 or raw_stds.size < 3:
      return None
    probs_lr = raw_probs[[1, 2]]
    stds_lr = raw_stds[[1, 2]]
    if not np.isfinite(probs_lr).all() or not np.isfinite(stds_lr).all():
      return None
    if np.any(probs_lr < 0.0) or np.any(probs_lr > 1.0) or np.any(stds_lr < 0.0):
      return None

    left_x = np.asarray(lane_lines[1].x, dtype=float)
    left_y = np.asarray(lane_lines[1].y, dtype=float)
    right_x = np.asarray(lane_lines[2].x, dtype=float)
    right_y = np.asarray(lane_lines[2].y, dtype=float)
    pos_x = np.asarray(model_v2.position.x, dtype=float)
    pos_y = np.asarray(model_v2.position.y, dtype=float)
    if not (LaneCenteringController._valid_path(left_x, left_y) and
            LaneCenteringController._valid_path(right_x, right_y) and
            LaneCenteringController._valid_path(pos_x, pos_y)):
      return None

    lookahead = max(v_ego * _LOOKAHEAD_TIME, _MIN_LOOKAHEAD)
    min_x = 0.5 * lookahead
    max_avail_x = min(float(left_x[-1]), float(right_x[-1]), float(pos_x[-1]))
    if float(left_x[0]) > min_x or float(right_x[0]) > min_x or float(pos_x[0]) > min_x:
      return None
    if max_avail_x < lookahead:
      return None

    win = (left_x >= min_x) & (left_x <= min(1.5 * lookahead, max_avail_x))
    if int(np.count_nonzero(win)) < 3:
      return None

    return probs_lr, stds_lr, left_x, left_y, right_x, right_y, pos_x, pos_y, lookahead, win

  def _compute_target(self, model_v2, v_ego: float, model_curvature: float,
                      offset: float, e2e_authority: float) -> tuple[bool, float]:
    try:
      extracted = self._extract_inputs(model_v2, v_ego)
    except (AttributeError, IndexError, TypeError, ValueError):
      return False, 0.0
    if extracted is None:
      return False, 0.0

    raw_probs, stds, left_x, left_y, right_x, right_y, pos_x, pos_y, lookahead, win = extracted

    # 1. 連續車道線信心估計與單線延續（對照 sunnypilot Blendful）
    lone_weight = float(np.interp(abs(model_curvature) * v_ego ** 2, _SMOOTH_LAT_ACCEL_BP, [0.5, 1.0]))
    probs = self._tick(self._line_probs, 0.5, raw_probs)
    absent = (probs < 0.3) & (lone_weight > 0.5)
    gone = self._tick(self._line_gone, 2.0, (raw_probs < 0.3).astype(float))
    missing = np.where(absent, 1.0, gone)
    dropping = bool(np.any((probs < 0.6 * self._tick(self._line_probs_slow, 3.0, raw_probs)) & ~absent))

    l_prob = float(probs[0] * np.interp(stds[0], _LINE_STD, [1.0, 0.0]))
    r_prob = float(probs[1] * np.interp(stds[1], _LINE_STD, [1.0, 0.0]))
    self._l_prob, self._r_prob = l_prob, r_prob

    if missing[1] > 0.8 and l_prob > 0.5:
      lane_trust = l_prob * lone_weight
    elif missing[0] > 0.8 and r_prob > 0.5:
      lane_trust = r_prob * lone_weight
    elif dropping:
      lane_trust = min(l_prob, r_prob)
    else:
      lane_trust = l_prob + r_prob - l_prob * r_prob

    if lone_weight > 0.5 and lane_trust < self._line_trust:
      lane_trust = self._line_trust + (lane_trust - self._line_trust) * self._target_dt / (lone_weight - 0.5 + self._target_dt)
    self._line_trust = lane_trust

    effective_authority = self._effective_authority(v_ego, e2e_authority)
    cruise_scale = 1.0 - _CRUISE_AUTHORITY_MAX_REDUCTION * effective_authority

    if lane_trust <= 0.0:
      self._trust = 0.0
      return True, 0.0
    if l_prob + r_prob <= 0.0:
      # 信任度正在淡出但兩線暫無有效值：沿用上一次 dk 並隨 lane_trust 收斂至 0
      self._trust = min(self._trust, lane_trust)
      return True, float(cruise_scale * self._trust * self._dk)

    # 2. 反變異數加權車道中心與 [0.5L, 1.5L] 視窗最小平方法曲率擬合
    x = left_x[win]
    l_win = left_y[win]
    r_win = right_y[win] if np.array_equal(left_x, right_x) else np.interp(x, right_x, right_y)

    half_width = self._lane_width.x / 2.0
    width_trust = 1.0
    if l_prob * r_prob > 0.5:
      width_at_lookahead = float(np.interp(lookahead, right_x, right_y) - np.interp(lookahead, left_x, left_y))
      width_trust = float(
        np.interp(width_at_lookahead, _LANE_WIDTH_TRUST_MIN, [0.0, 1.0]) *
        np.interp(width_at_lookahead, _LANE_WIDTH_TRUST_MAX, [1.0, 0.0])
      )
      if width_trust > 0.0:
        self._tick(self._lane_width, 10.0, float(np.clip(width_at_lookahead, *_LANE_WIDTH_CLIP)))
      half_width = np.clip(r_win - l_win, *_LANE_WIDTH_CLIP) / 2.0
    lane_trust *= width_trust

    l_var = max(float(stds[0]), 1e-3) ** 2 / max(l_prob, 1e-4)
    r_var = max(float(stds[1]), 1e-3) ** 2 / max(r_prob, 1e-4)
    center = (r_var * (l_win + half_width) + l_var * (r_win - half_width)) / (l_var + r_var)
    weight = 1.0 / (l_var * r_var / (l_var + r_var) + _POINT_STD ** 2)

    median_hw = float(np.median(half_width))
    max_safe_offset = min(_MAX_OFFSET, max(0.0, median_hw - _MIN_CENTER_TO_LINE))
    target_center = center + float(np.clip(offset, -max_safe_offset, max_safe_offset))

    plan_x = np.interp(x, pos_x, pos_y)
    plan_share = float(np.interp(abs(model_curvature) * lookahead ** 2 / 2.0, [0.5, 2.0], [0.3, 0.5]))
    ref_y = (1.0 - plan_share) * model_curvature * x ** 2 / 2.0 + plan_share * plan_x
    error = np.clip(target_center - ref_y, -1.0, 1.0)
    dk = float(2.0 * np.sum(weight * error * x ** 2) / np.sum(weight * x ** 4))

    # 3. 模型主動避讓（going_around）與彎道內切（inside_curve）判斷
    left_now = float(left_y[0])
    right_now = float(right_y[0])
    hw_now = float(np.clip(right_now - left_now, *_LANE_WIDTH_CLIP) / 2.0) if l_prob * r_prob > 0.5 else self._lane_width.x / 2.0
    center_now = (l_prob * (left_now + hw_now) + r_prob * (right_now - hw_now)) / (l_prob + r_prob)
    plan_y = float(np.interp(lookahead, pos_x, pos_y))
    model_offset = plan_y - float(np.interp(lookahead, x, center))

    if min(gone) > 0.5:
      self._usual_offset.initialized = False
    usual = self._usual_offset.x if self._usual_offset.initialized else model_offset
    swerve = abs(model_offset - usual) - 0.25 * abs(model_curvature) * lookahead ** 2 / 2.0
    away = swerve - abs(-center_now - usual)
    lane_curvature = float(2.0 * np.polyfit(x, center, 2)[0])
    inside_curve = abs(lane_curvature) * lookahead ** 2 / 2.0 > 0.1 and (model_offset - usual) * lane_curvature > 0.0
    self._since_turning = 0.0 if abs(model_curvature) * lookahead ** 2 / 2.0 > 0.5 else self._since_turning + self._target_dt
    if inside_curve:
      self._going_around = False
    elif away > _YIELD[0] and self._since_turning > 2.0:
      self._going_around = True
    elif swerve < _YIELD[0] / 2.0:
      self._going_around = False
    self._tick(self._usual_offset, 20.0 if self._going_around else 10.0, model_offset)

    if inside_curve:
      model_yield = float(np.interp(
        abs(model_offset) - abs(center_now) - 0.25 * abs(model_curvature) * lookahead ** 2 / 2.0,
        (0.5, 1.0),
        [1.0, 0.0],
      ))
    elif self._going_around:
      model_yield = float(np.interp(swerve, (_YIELD[0] / 2.0, _YIELD[0]), [1.0, 0.0]))
    else:
      model_yield = float(np.interp(away, _YIELD, [1.0, 0.0]))

    # 4. 整合 UI e2e_authority、濾波後的模型路徑信心度與低速覆蓋斜坡
    confidence_weight = 1.0
    try:
      pos_y_std = np.asarray(model_v2.position.yStd, dtype=float)
      if self._valid_path(pos_x, pos_y_std):
        path_std = float(np.interp(lookahead, pos_x, pos_y_std))
        if path_std >= 0.0:
          filtered_std = float(self._tick(self._path_std, _E2E_PATH_STD_TAU, path_std))
          confidence_weight = 1.0 - float(np.clip(
            (filtered_std - _E2E_CONFIDENCE_RAMP_START) / (_E2E_MAX_PATH_STD - _E2E_CONFIDENCE_RAMP_START),
            0.0,
            1.0,
          ))
    except (AttributeError, TypeError, ValueError):
      pass

    lane_trust *= 1.0 - effective_authority * confidence_weight * (1.0 - model_yield)

    # 5. 非對稱信任度更新：下降立即生效且鎖住 dk 不得放大；回升以 1.5s 緩慢恢復
    if lane_trust < self._trust:
      dk = float(np.clip(dk, min(self._dk, 0.0), max(self._dk, 0.0)))
    if lane_trust < self._trust:
      self._trust = lane_trust
    else:
      self._trust = self._trust + (lane_trust - self._trust) * self._target_dt / (_TRUST_RECOVERY_TAU + self._target_dt)
    self._dk = dk
    return True, float(cruise_scale * self._trust * dk)

  @staticmethod
  def _effective_authority(v_ego: float, e2e_authority: float) -> float:
    e2e_authority = float(np.clip(e2e_authority, 0.0, 1.0))
    if e2e_authority <= 0.0:
      return 0.0
    speed_ratio = float(np.clip(
      (v_ego - _E2E_SPEED_RAMP_START_MS) / (_E2E_SPEED_RAMP_END_MS - _E2E_SPEED_RAMP_START_MS),
      0.0,
      1.0,
    ))
    return 1.0 * (1.0 - speed_ratio) + e2e_authority * speed_ratio


def get_raw_lane_centering_correction(model_v2, v_ego: float, offset: float,
                                      e2e_authority: float, model_curvature: float = 0.0) -> tuple[bool, float]:
  """回傳無狀態單幀車道置中曲率估計（供視覺化或診斷使用）。"""
  try:
    v_ego = float(v_ego)
    offset = float(offset)
    e2e_authority = float(e2e_authority)
    model_curvature = float(model_curvature)
    if not np.isfinite([v_ego, offset, e2e_authority, model_curvature]).all():
      return False, 0.0
    extracted = LaneCenteringController._extract_inputs(model_v2, v_ego)
    if extracted is None:
      return False, 0.0
    raw_probs, stds, left_x, left_y, right_x, right_y, pos_x, pos_y, lookahead, win = extracted
    l_prob = float(raw_probs[0] * np.interp(stds[0], _LINE_STD, [1.0, 0.0]))
    r_prob = float(raw_probs[1] * np.interp(stds[1], _LINE_STD, [1.0, 0.0]))
    if l_prob + r_prob <= 0.0:
      return False, 0.0
    x = left_x[win]
    l_win = left_y[win]
    r_win = right_y[win] if np.array_equal(left_x, right_x) else np.interp(x, right_x, right_y)
    half_width = np.clip(r_win - l_win, *_LANE_WIDTH_CLIP) / 2.0 if l_prob * r_prob > 0.5 else _LANE_WIDTH_DEFAULT / 2.0
    l_var = max(float(stds[0]), 1e-3) ** 2 / max(l_prob, 1e-4)
    r_var = max(float(stds[1]), 1e-3) ** 2 / max(r_prob, 1e-4)
    center = (r_var * (l_win + half_width) + l_var * (r_win - half_width)) / (l_var + r_var)
    weight = 1.0 / (l_var * r_var / (l_var + r_var) + _POINT_STD ** 2)
    max_safe_offset = min(_MAX_OFFSET, max(0.0, float(np.median(half_width)) - _MIN_CENTER_TO_LINE))
    target_center = center + float(np.clip(offset, -max_safe_offset, max_safe_offset))
    plan_x = np.interp(x, pos_x, pos_y)
    plan_share = float(np.interp(abs(model_curvature) * lookahead ** 2 / 2.0, [0.5, 2.0], [0.3, 0.5]))
    ref_y = (1.0 - plan_share) * model_curvature * x ** 2 / 2.0 + plan_share * plan_x
    error = np.clip(target_center - ref_y, -1.0, 1.0)
    dk = float(2.0 * np.sum(weight * error * x ** 2) / np.sum(weight * x ** 4))
    trust = l_prob + r_prob - l_prob * r_prob
    effective_authority = LaneCenteringController._effective_authority(v_ego, e2e_authority)
    cruise_scale = 1.0 - _CRUISE_AUTHORITY_MAX_REDUCTION * effective_authority
    return True, float(cruise_scale * trust * dk)
  except (AttributeError, IndexError, TypeError, ValueError):
    return False, 0.0


def get_lane_centering_visual_direction(model_v2, v_ego: float, offset: float, e2e_authority: float,
                                        enabled: bool, lat_active: bool, pause_on_signal: bool = False,
                                        turn_signal_active: bool = False,
                                        applied_correction: float | None = None) -> int:
  """回傳 1 表示向右修正、-1 表示向左修正、0 表示目前沒有修正在作用中。"""
  if not enabled or not lat_active or (pause_on_signal and turn_signal_active):
    return 0

  try:
    v_ego = float(v_ego)
    offset = float(offset)
    e2e_authority = float(e2e_authority)
    if not np.isfinite([v_ego, offset, e2e_authority]).all() or v_ego < _MIN_V_EGO:
      return 0
    if model_v2.meta.laneChangeState != log.LaneChangeState.off:
      return 0
  except (AttributeError, TypeError, ValueError):
    return 0

  valid, correction = get_raw_lane_centering_correction(
    model_v2,
    v_ego,
    float(np.clip(offset, -_MAX_OFFSET, _MAX_OFFSET)),
    float(np.clip(e2e_authority, 0.0, 1.0)),
  )
  if not valid or not np.isfinite(correction):
    return 0
  if applied_correction is not None and np.isfinite(applied_correction) and \
      abs(applied_correction) > _VISUAL_CORRECTION_EPSILON:
    correction = float(applied_correction)
  if abs(correction) <= _VISUAL_CORRECTION_EPSILON:
    return 0
  return 1 if correction > 0.0 else -1
