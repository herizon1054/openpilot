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
from dragonpilot.selfdrive.controls.lib.lon_acm import ACM
from dragonpilot.selfdrive.controls.lib.lon_lbm import LBM
from dragonpilot.selfdrive.controls.lib.stop_hold import StopHold  # dp - sunnypilot b12d757 stop release debounce
from dragonpilot.selfdrive.controls.lib.lon_apm import APM
from dragonpilot.selfdrive.controls.lib.dp_lon_params import DP_LON

from dragonpilot.selfdrive.controls.lib.lon_accel_personality import AccelPersonalityController
from dragonpilot.selfdrive.controls.lib.lon_accel_logger import AccelLogger
from dragonpilot.selfdrive.controls.lib.lon_dtsc import DTSC
import time
from dragonpilot.selfdrive.controls.lib.lon_traffic_stop import TrafficStop, approach_candidate, opview_nodes_from_record  # dp - 紅綠燈停等
from openpilot.common.params import Params
from openpilot.system.opview.common import ExpCommandReader  # opview 動態E2E模式-OSM判定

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
  # plain dict without it; the dp logger/ACM only run when it is there
  try:
    sm[service]
    return True
  except KeyError:
    return False

def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=A_CRUISE_MIN,
                     max_accel_override=None):  # dp - accel personality supplies its own max
  a_max = ACCEL_MAX if max_accel_override is None else min(ACCEL_MAX, max_accel_override)
  target_accel = np.clip(v_cruise - v_ego, a_min, a_max)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  target_accel = float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))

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
    self.a_approach = None  # dp - traffic stop 滑行 / 輕煞候選（None = 不參與）
    self.output_a_target = init_a
    self.stop_hold = StopHold()  # must exist before the output_should_stop setter runs
    self.output_should_stop = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)
    self.acm = ACM()
    self.lbm = LBM()
    self.apm = APM()

    # dp - accel personality
    self.accel_personality = AccelPersonalityController()
    self.accel_logger = AccelLogger(CP)
    self.dtsc = DTSC()  # dp - dynamic turn speed control
    # opview 動態E2E模式-OSM判定: 手機經 serverd :5088 /api/opview/exp_command 寫 /dev/shm, 有效時間內 'blended' = 要 E2E
    self.opview_exp = ExpCommandReader()
    self.opview_mode = None
    # dp - traffic stop: 開關走 DP_LON（needs_restart）；距離微調每 1 s 讀一次，可即時調
    self.traffic_stop = TrafficStop()
    self._ts_params = Params()
    self._ts_adjust_m = 0.0
    self._ts_param_t = 0
    self._ts_log_state = None
    self.traffic_stop_enabled = False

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
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0
      a_cruise_min = A_FORCE_DECEL_MIN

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
      self.a_approach = None
      self.accel_boost.reset()
      self.curve_speed.reset()

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    if DP_LON["dp_lon_apm"]:
      personality = self.apm.get_personality(v_ego, personality)

    # dp - accel personality
    self.accel_personality.update(sm)
    if has_cc:
      self.accel_logger.update(sm, grade_accel)
    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    # dp - traffic stop（只在 op 縱向時有意義；reset_state 時不輸出）
    ts_enabled = bool(DP_LON.get("dp_lon_traffic_stop")) and self.CP.openpilotLongitudinalControl and not reset_state
    self.traffic_stop_enabled = ts_enabled
    self._update_traffic_stop_params()
    # dp - traffic stop 第三階段：opview 路口先驗（固定開啟；opview 不在線時模組自己退回只靠模型）
    ts_opview = None
    if ts_enabled:
      self.opview_exp.mode()  # 刷新 .last（最多每 0.1 s 讀一次檔）
      ts_opview = opview_nodes_from_record(self.opview_exp.last, time.monotonic(), v_ego)
    self.traffic_stop.update(enabled=ts_enabled, model=sm['modelV2'], car_state=sm['carState'],
                             lead_one=sm['radarState'].leadOne, v_ego=v_ego, a_ego=sm['carState'].aEgo,
                             v_cruise=v_cruise, distance_adjust_m=self._ts_adjust_m,
                             mono_time=sm.logMonoTime['modelV2'] if hasattr(sm, 'logMonoTime') else None,
                             opview=ts_opview)
    self._log_traffic_stop(v_ego)
    # 刻意不把 traffic_stop.cruise_v_limit 接到 v_cruise：ACM 會把「v_cruise 被調低」當成超速而改滑行，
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
    # ACM - Adaptive Coasting Module
    if has_cc:
      self.acm.log_coast(sm)   # collect-only coast/drag samples, regardless of ACM being enabled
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

    self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, self.output_a_target, self.dt, a_cruise_min,
                                     max_accel_override=self.accel_personality.get_max_accel(v_ego) if self.accel_personality.is_enabled() else None)  # dp - accel personality
    # dp - acm (port of dragonpilot/dev a018d81): over the set speed with no lead near, the cruise accel coasts
    # instead of braking back down. Only cruise changes: min() below still takes whatever the lead MPC or the
    # model ask for, and writing a_cruise itself lets upstream's jerk limit ramp the braking back in when ACM
    # lets go. Force decel counts as user control: it sets v_cruise to 0, which would otherwise look like overspeed.
    if DP_LON["dp_lon_acm"] and has_cc:
      self.acm.update_states(sm['carControl'], sm['radarState'], reset_state or sm['controlsState'].forceDecel, v_ego, v_cruise)
      self.a_cruise = self.acm.coast(self.a_cruise)
    # dp - traffic stop D12：opview 說前方有路口且模型規劃減速 / 停車 -> 收油滑行（引擎煞車），滑行不夠時輕煞。
    # D23：獨立一個候選，不寫進 self.a_cruise（那是跨幀狀態，壓低後會讓 cruise_should_stop 提早成立，停車位置不固定）。
    # 這個候選只會多減速，不發 should_stop；停不停由 MPC / e2e / 巡航決定。沒有 pitch 就不做（同 ACM）。
    approach_accel = None
    if self.traffic_stop.coast and grade_accel is not None:
      approach_accel = COAST_FLAT_ACCEL + grade_accel
      if self.traffic_stop.light_brake is not None:
        approach_accel = min(approach_accel, self.traffic_stop.light_brake)
      elif self.traffic_stop.hold_speed:
        approach_accel = max(approach_accel, 0.0)  # 已經夠慢或還很遠：維持車速，不加速
    self.a_approach = approach_candidate(self.a_approach, approach_accel, self.a_cruise, a_prev,
                                         np.interp(self.v_desired_filter.x, J_CRUISE_BP, J_CRUISE_VALS), self.dt)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, curve_offset)

    candidates = [(output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
                  (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop)]

    if self.a_approach is not None:
      candidates.append((self.a_approach, LongitudinalPlanSource.cruise, False))

    # v1.0 always blends e2e; dp LBM (when enabled) replaces the e2e candidate
    # with a cruise/e2e blend ratio from brake-disengage predictions.
    # No 'blend' LongitudinalPlanSource in cereal, so the candidate is tagged e2e.
    # opview: 'blended' -> LBM 目標比例 1 (純 e2e); 'acc' / None -> 不介入 (和 sunnypilot 版一樣不處理 'acc')。
    # LBM 關閉時 v1.0 本來就一直有 e2e 候選, 手機指令沒有影響。
    self.opview_mode = self.opview_exp.mode()
    if DP_LON["dp_lon_lbm"]:
      self.lbm.update(sm, force_e2e=self.opview_mode == 'blended')
      # D23：混合的基準也要包含滑行 / 輕煞候選，否則 LBM 會用沒壓低的巡航去混，收油變慢
      blend_base = min(c[0] for c in candidates)
      blend_accel = self.lbm.get_blend(v_ego, blend_base, output_a_target_e2e)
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

  def _log_traffic_stop(self, v_ego):
    ts = self.traffic_stop
    key = (ts.state, ts.reason, ts.obstacle_m is not None, ts.coast, ts.light_brake is not None)
    if key != self._ts_log_state:
      self._ts_log_state = key
      cloudlog.event("traffic_stop", state=int(ts.state), reason=ts.reason, obstacle_m=ts.obstacle_m,
                     stop_dist_m=ts.stop_dist_m, x_raw=round(ts.x_raw, 2), v_ego=round(v_ego, 2),
                     grade=round(ts.ahead_grade, 4), opview_gate=int(ts.opview_gate), opview_node_m=ts.opview_node_m,
                     coast=ts.coast, coast_node_m=ts.coast_node_m, light_brake=ts.light_brake,
                     hold_speed=ts.hold_speed, model_v=round(ts.model_v, 2))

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
    # +coast = 滑行中、+light = 輕煞中、+hold = 維持車速（不改 capnp）
    ext.reason = str(ts.reason) + ("+light" if ts.light_brake is not None else "+hold" if ts.hold_speed and ts.coast else "+coast" if ts.coast else "")
    ext.modelBig = bool(getattr(sm['modelV2'], 'big', False))
    ext.aheadGrade = float(ts.ahead_grade)
    ext.enabled = bool(self.traffic_stop_enabled)
    ext.opviewGate = ('off', 'stale', 'match', 'block')[int(ts.opview_gate)]
    ext.opviewNodeM = float(ts.opview_node_m) if ts.opview_node_m is not None else -1.0
    pm.send('longitudinalPlanExt', ext_send)
