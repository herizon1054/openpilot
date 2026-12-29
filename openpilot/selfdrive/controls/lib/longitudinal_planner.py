#!/usr/bin/env python3
import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog
from dragonpilot.selfdrive.controls.lib.lon_lbm import LBM
from dragonpilot.selfdrive.controls.lib.stop_hold import StopHold  # dp - sunnypilot b12d757 stop release debounce
from dragonpilot.selfdrive.controls.lib.lon_apm import APM
from dragonpilot.selfdrive.controls.lib.dp_lon_params import DP_LON

from dragonpilot.selfdrive.controls.lib.lon_accel_personality import AccelPersonalityController
from dragonpilot.selfdrive.controls.lib.lon_accel_logger import AccelLogger
from dragonpilot.selfdrive.controls.lib.lon_dtsc import DTSC
from dragonpilot.selfdrive.controls.lib.lon_traffic_stop import TrafficStop  # dp - 紅綠燈停等
from dragonpilot.selfdrive.controls.lib.lon_osm_e2e import CAM_MODES, CURVE_MODES, CurveDecider, OsmE2E, PROFILES as OSM_E2E_PROFILES  # dp - 動態 E2E（OSM）
from openpilot.common.params import Params

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
A_CRUISE_MIN = -0.5
A_FORCE_DECEL_MIN = -1.2  # unresponsive driver, soft disable
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]

# dp - accel logger: flat-ground coast baseline; subtract to isolate the grade term
def get_coast_accel(pitch):
  return np.sin(pitch) * -5.65 - 0.3  # fitted from data using xx/projects/allow_throttle/compute_coast_accel.py

COAST_FLAT_ACCEL = get_coast_accel(0.0)

def _sm_has(sm, service):
  # dp - plannerd subscribes carControl, but test harnesses (longitudinal maneuvers) pass a
  # plain dict without it; the dp logger only runs when it is there
  try:
    sm[service]
    return True
  except KeyError:
    return False

def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=A_CRUISE_MIN,
                     max_accel_override=None,  # dp - accel personality supplies its own max
                     jerk_up_from_target=False):  # dp - Candy-OSM: accel recovers from the actual output, not from a_cruise
  a_max = ACCEL_MAX if max_accel_override is None else min(ACCEL_MAX, max_accel_override)
  target_accel = np.clip(v_cruise - v_ego, a_min, a_max)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  a_upper_prev = min(a_cruise_prev, a_target_prev) if jerk_up_from_target else a_cruise_prev
  target_accel = float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_upper_prev + j_cruise * dt))

  return target_accel


class LongitudinalPlanner:
  # dp - [與 cp 的刻意分歧] 移植 sunnypilot b12d757（debounce stop release）：shouldStop 由 1 變 0 時
  # 要連續 0.1 s（2 幀）才放開，避免只掉 1～2 幀就讓 longcontrol 離開 stopping、放掉煞車。
  # 進入停車不延遲；起步最多晚 0.1 s。cp master（104c687）沒有這個去抖動。
  # update() 每幀指定 output_should_stop：短於去抖動時間的放開會維持停車
  @property
  def output_should_stop(self) -> bool:
    return self.stop_hold.should_stop

  @output_should_stop.setter
  def output_should_stop(self, should_stop: bool) -> None:
    self.stop_hold.update(should_stop)

  def __init__(self, CP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    self.fcw = False
    self.dt = dt
    self.accel_boost = AccelBoost()
    self.curve_speed = CurveSpeed(dt)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.output_a_target = init_a
    self.stop_hold = StopHold()  # must exist before the output_should_stop setter runs
    self.output_should_stop = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)
    self.lbm = LBM()
    self.apm = APM()

    # dp - accel personality + ACM (Candy0707 Candy-OSM), one switch
    self.accel_personality = AccelPersonalityController(CP, self.mpc)
    self.accel_logger = AccelLogger(CP)
    self.dtsc = DTSC()  # dp - dynamic turn speed control
    # dp - traffic stop: 開關走 DP_LON（needs_restart）；距離微調每 1 s 讀一次，可即時調
    self.traffic_stop = TrafficStop()
    self._ts_params = Params()
    self._ts_adjust_m = 0.0
    self._ts_param_t = 0
    self._ts_log_state = None
    self.traffic_stop_enabled = False
    # dp - 動態 E2E（OSM，comma 端）: osm_mapd 的前方號誌 -> 要求純 e2e
    self.osm_e2e = OsmE2E()
    self._osm_e2e_profile = "mid"
    self._osm_e2e_junctions = False
    self._osm_e2e_camera = False
    self._osm_e2e_curve = None
    self._osm_e2e_cam_tol = None
    self._osm_e2e_param_t = 19  # 第一次 update 就讀

  def update(self, sm):
    has_cc = _sm_has(sm, 'carControl')
    if has_cc and len(sm['carControl'].orientationNED) == 3:
      grade_accel = get_coast_accel(sm['carControl'].orientationNED[1]) - COAST_FLAT_ACCEL  # dp - accel logger grade term
    else:
      grade_accel = None  # no pitch -> logger fails closed

    v_ego = sm['carState'].vEgo
    personality = sm['selfdriveState'].personality
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    a_cruise_min = A_CRUISE_MIN
    a_cruise_max = None
    self.accel_personality.update(sm)  # dp - accel personality
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0
      a_cruise_min = A_FORCE_DECEL_MIN
    elif self.accel_personality.is_enabled():
      a_cruise_min, a_cruise_max = self.accel_personality.get_accel_limits(v_ego)

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET
    reset_state = reset_state or not v_cruise_initialized

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = np.clip(sm['carState'].aEgo, ACCEL_MIN, ACCEL_MAX)
      self.a_cruise = self.output_a_target
      self.accel_boost.reset()
      self.curve_speed.reset()
      self.accel_personality.reset()
      self.accel_personality.acm.reset()

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    if DP_LON["dp_lon_apm"]:
      personality = self.apm.get_personality(v_ego, personality)

    if has_cc:
      self.accel_logger.update(sm, grade_accel)
    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    # dp - traffic stop（只在 op 縱向時有意義；reset_state 時不輸出）
    ts_enabled = bool(DP_LON.get("dp_lon_traffic_stop")) and self.CP.openpilotLongitudinalControl and not reset_state
    self.traffic_stop_enabled = ts_enabled
    self._update_traffic_stop_params()
    # dp - 動態 E2E（OSM）：traffic stop 的路口先驗和下面的 LBM 都用，先更新
    self._update_osm_e2e(sm, v_ego)
    # dp - traffic stop 第三階段：路口先驗（沒開 OSM、或不確定在哪條路時，模組自己退回只靠模型）
    ts_opview = self.osm_e2e.junction_prior() if ts_enabled else None
    self.traffic_stop.update(enabled=ts_enabled, model=sm['modelV2'], car_state=sm['carState'],
                             lead_one=sm['radarState'].leadOne, v_ego=v_ego, a_ego=sm['carState'].aEgo,
                             v_cruise=v_cruise, distance_adjust_m=self._ts_adjust_m,
                             mono_time=sm.logMonoTime['modelV2'] if hasattr(sm, 'logMonoTime') else None,
                             opview=ts_opview)
    self._log_traffic_stop(v_ego)
    # 刻意不把 traffic_stop.cruise_v_limit 接到 v_cruise：加速個性化會把「v_cruise 被調低」當成超速而改滑行，
    # 這層備援反而失效；且 a_cruise 下限只有 -0.5。MPC 第三欄 + 最後 min() 已足夠（文件 5.4）。

    if self.CP.openpilotLongitudinalControl:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
      # dp - DTSC constraints (self-gates on dp_lon_dtsc param; CurveSpeed stacks)
      a_min_arr, a_max_arr = self.dtsc.get_mpc_constraints(sm['modelV2'], v_ego, ACCEL_MIN, ACCEL_MAX)
      self.mpc.update(sm['modelV2'], sm['radarState'], personality=personality, a_min_arr=a_min_arr, a_max_arr=a_max_arr,
                      stop_obstacle_m=self.traffic_stop.obstacle_m)
    else:
      self.mpc.set_cur_state(v_ego, sm['carState'].aEgo)
      self.mpc.update(None, sm['radarState'], personality=personality)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    action_t =  self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)
    curve_offset = self.curve_speed.update(sm['modelV2'], sm['vehicleParameters'].roll)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration + curve_offset
    output_should_stop_e2e = sm['modelV2'].action.shouldStop

    # dp - accel personality + ACM: same call order as Candy-OSM (limits used below are from the previous frame)
    self.accel_personality.update_target(sm, self.v_desired_filter.x, self.output_a_target, v_cruise)
    self.accel_personality.acm.update_target(sm, self.v_desired_filter.x, self.output_a_target, v_cruise)
    self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, self.output_a_target, self.dt, a_cruise_min,
                                     max_accel_override=a_cruise_max, jerk_up_from_target=self.accel_personality.is_enabled())
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    # dp - APM: 把 APM 調整後的 personality 也交給 accel boost（v1.0 新增的 e2e 加速），起步時 e2e 路徑才會跟著變積極。
    # 不傳的話 accel boost 只讀 selfdriveState，APM 只影響 MPC（跟車距離、jerk 權重）。
    output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, curve_offset, personality=personality)

    candidates = [(output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
                  (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop)]

    # dp - ACM (Candy-OSM): early gentle decel towards a slower lead, extra candidate for min() below
    if self.accel_personality.is_enabled():
      output_a_target_acm = self.accel_personality.acm.get_acm_ctrl_acc(output_a_target_mpc)
      candidates.append((output_a_target_acm, LongitudinalPlanSource.acm, should_stop(v_ego, output_a_target_acm)))

    # v1.0 always blends e2e; dp LBM (when enabled) replaces the e2e candidate
    # with a cruise/e2e blend ratio from brake-press predictions.
    # No 'blend' LongitudinalPlanSource in cereal, so the candidate is tagged e2e.
    # 動態 E2E（OSM）要求時：LBM 當幀純 e2e，結束當幀跳回。LBM 關閉時 v1.0 本來就一直有 e2e 候選，沒有影響。
    if DP_LON["dp_lon_lbm"]:
      # dp - traffic stop: 模型已規劃停車（不是辨識燈號）、停止線還沒交給 MPC 時也要純 e2e，否則 30 km/h 以上 LBM 會把 e2e 的減速稀釋掉
      self.lbm.update(sm, force_e2e=self.traffic_stop.wants_e2e, osm_e2e=self.osm_e2e.active)
      blend_accel = self.lbm.get_blend(v_ego, min(output_a_target_mpc, self.a_cruise), output_a_target_e2e)
      candidates.append((blend_accel, LongitudinalPlanSource.e2e, output_should_stop_e2e))
    else:
      candidates.append((output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e))

    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    self.output_should_stop = any(should_stop for _, _, should_stop in candidates)
    self.output_a_target = np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX)

    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0

  def _update_traffic_stop_params(self):
    self._ts_param_t += 1
    if self._ts_param_t >= 20:
      self._ts_param_t = 0
      try:
        self._ts_adjust_m = float(np.clip(float(self._ts_params.get("dp_lon_traffic_stop_offset_m") or 0), -5, 5))
      except (TypeError, ValueError):
        self._ts_adjust_m = 0.0

  def _update_osm_e2e(self, sm, v_ego):
    enabled = bool(DP_LON.get("dp_lon_osm_e2e")) and _sm_has(sm, 'liveMapDataSP') and hasattr(sm, 'logMonoTime')
    if enabled:
      self._osm_e2e_param_t += 1
      if self._osm_e2e_param_t >= 20:
        self._osm_e2e_param_t = 0
        self._osm_e2e_junctions = self._ts_params.get_bool("dp_lon_osm_e2e_junctions")
        self._osm_e2e_camera = str(self._ts_params.get("LanguageSetting")).removeprefix("main_") == "zh-CHT"  # 只有繁體版有
        try:
          self._osm_e2e_cam_tol = CAM_MODES[int(self._ts_params.get("dp_lon_osm_e2e_cam", return_default=True))]
        except (TypeError, ValueError, IndexError):
          self._osm_e2e_cam_tol = None
        try:
          self._osm_e2e_profile = OSM_E2E_PROFILES[int(self._ts_params.get("dp_lon_osm_e2e_dist", return_default=True))]
        except (TypeError, ValueError, IndexError):
          self._osm_e2e_profile = "mid"
        try:
          self._osm_e2e_curve = CURVE_MODES[int(self._ts_params.get("dp_lon_osm_e2e_curve", return_default=True))]
        except (TypeError, ValueError, IndexError):
          self._osm_e2e_curve = None
      self.osm_e2e.update(True, sm['liveMapDataSP'], sm.logMonoTime['liveMapDataSP'], sm.valid['liveMapDataSP'],
                          sm.logMonoTime['modelV2'] * 1e-9, v_ego, self._osm_e2e_profile, self._osm_e2e_junctions,
                          self._osm_e2e_camera, self._osm_e2e_cam_tol, self._osm_e2e_curve)
    else:
      self.osm_e2e.update(False, None, 0, False, 0.0, v_ego)

  def _log_traffic_stop(self, v_ego):
    ts = self.traffic_stop
    key = (ts.state, ts.reason, ts.obstacle_m is not None)
    if key != self._ts_log_state:
      self._ts_log_state = key
      cloudlog.event("traffic_stop", state=int(ts.state), reason=ts.reason, obstacle_m=ts.obstacle_m,
                     stop_dist_m=ts.stop_dist_m, x_raw=round(ts.x_raw, 2), v_ego=round(v_ego, 2),
                     grade=round(ts.ahead_grade, 4), opview_gate=int(ts.opview_gate), opview_node_m=ts.opview_node_m)

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime - sm.logMonoTime['modelV2']) / 1e9
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True

    pm.send('longitudinalPlan', plan_send)

    # dp - traffic stop state for selfdrived alerts / UI / rlog
    ext_send = messaging.new_message('longitudinalPlanExt')
    ext_send.valid = plan_send.valid
    ts = self.traffic_stop
    ext = ext_send.longitudinalPlanExt
    ext.trafficStopState = ('cruise', 'stopping', 'stopped')[int(ts.state)]
    ext.trafficStopBraking = bool(ts.braking)
    ext.trafficLight = ('off', 'red', 'green')[int(ts.traffic_state)]
    ext.obstacleM = float(ts.obstacle_m) if ts.obstacle_m is not None else -1.0
    ext.stopDistM = float(ts.stop_dist_m) if ts.stop_dist_m is not None else -1.0
    ext.reason = str(ts.reason)
    ext.modelBig = bool(getattr(sm['modelV2'], 'big', False))
    ext.aheadGrade = float(ts.ahead_grade)
    ext.enabled = bool(self.traffic_stop_enabled)
    ext.opviewGate = ('off', 'stale', 'match', 'block')[int(ts.opview_gate)]
    ext.opviewNodeM = float(ts.opview_node_m) if ts.opview_node_m is not None else -1.0
    ext.osmE2e.active = bool(self.osm_e2e.active)
    ext.osmE2e.targetM = float(self.osm_e2e.target_m)
    ext.osmE2e.enterM = float(self.osm_e2e.enter_m)
    ext.osmE2e.kind = self.osm_e2e.kind
    ext.osmE2e.reason = self.osm_e2e.reason
    ext.osmE2e.camActive = bool(self.osm_e2e.cam_decider.command)
    ext.osmE2e.camM = float(self.osm_e2e.cam_m)
    ext.osmE2e.camLimitKph = float(self.osm_e2e.cam[2]) if self.osm_e2e.cam is not None else 0.0
    ext.osmE2e.camReason = self.osm_e2e.cam_decider.why
    ext.osmE2e.camAlert = bool(self.osm_e2e.cam_alert)
    ext.osmE2e.camOver = bool(self.osm_e2e.cam_over)
    curve = self.osm_e2e.curve_decider
    ext.osmE2e.curveActive = bool(curve.active)
    ext.osmE2e.curveM = float(self.osm_e2e.curve_m)
    ext.osmE2e.curveLatG = float(sm['carState'].vEgo ** 2 * abs(curve.crit[1]) / CurveDecider.GRAVITY) if curve.crit is not None else 0.0
    ext.osmE2e.curveReason = curve.why
    pm.send('longitudinalPlanExt', ext_send)
