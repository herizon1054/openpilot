import numpy as np
from opendbc.car.structs import car
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.common.pid import PIDController
from openpilot.selfdrive.modeld.constants import ModelConstants

CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]

LongCtrlState = car.CarControl.Actuators.LongControlState

# ==============================================================================
# [dp1.0_crazy 刻意分歧] 煞停柔化（仿 Candy0707/openpilot update 的 longcontrol stopping，只限 Toyota）2026-12-20
#   1. 停車段還在滑行（v < 0.3 m/s、輪速未歸零）時繼續跟規劃的 a_target，減速至少 -0.20，
#      停住那一下較柔（模擬：緩停停住瞬間 -0.58 → -0.30 m/s²，停車位置差 < 4 cm）。
#   2. 完全停住後以每秒 2.0（原廠 1.0）加深到 stopAccel，保持力 0.8～0.9 s 到滿（原廠約 1.05 s）。
#   其他品牌完全不經過新分支，行為與原廠逐位元相同（tests/test_longcontrol_soft_stop.py）。
#   3. 2026-12-22 修正（rlog 7397929a）：同一次 stopping 一旦停住過就鎖住，之後 Toyota 輪速雜訊讓
#      CS.standstill 短暫掉回 0 也不再回到滑行分支。原本會把已加深的保持力（例 -0.64）重設成 -0.20，
#      -0.20 擋不住怠速蠕行，車在 3.4 m 停住後又往前溜到 2.0 m。鎖住後與原廠一樣只會往 stopAccel 加深；
#      離開 stopping 才解鎖。
# 恢復原狀：
#   - 最快：把下面的 SOFT_STOP_BRANDS 改成空 tuple `()`，所有品牌（含 Toyota）回到原廠停車行為；
#   - 或整個 revert 這個 commit（會連同測試一起移除）。
# ==============================================================================
# 煞停柔化只套用在這些品牌（Toyota 的 longitudinalTuning kp/ki 為 0，已模擬停車位置不變）
SOFT_STOP_BRANDS = ("toyota",)
# stopping 滑行段的最小減速（同 Candy0707 update 的 -0.20）
STOPPING_ROLL_MIN_DECEL = -0.20
# 煞停柔化：完全停住後加深到 stopAccel 的速率（m/s^2 每秒）。原廠 1.0；柔化版滑行段結束時煞車較淺，
# 用 2.0 讓停住後到滿保持力的時間（約 0.8～0.9 s）不比原廠（約 1.05 s）慢。停住後才加深，不影響停住那一下。
SOFT_STOP_HOLD_RATE = 2.0
# 2026-12-24 修正：滑行段超過這個時間還沒停住（怠速蠕行、下坡，-0.20 擋不住），最小減速就開始加深，
# 直到 stopAccel。原本滑行段沒有時間上限，規劃的 a_target 接近 0 時會一直只送 -0.20、車子停不下來；
# 原廠是一進 stopping 就每秒加深 1.0，一定停得住。0.3 m/s 以 -0.20 停下約需 1.5 s，正常煞停不受影響。
SOFT_STOP_ROLL_TIMEOUT = 1.5
SOFT_STOP_ROLL_RATE = 1.0


def long_control_state_trans(active, long_control_state, should_stop, brake_pressed, cruise_standstill):
  starting_condition = (not should_stop and
                        not cruise_standstill and
                        not brake_pressed)

  if not active:
    long_control_state = LongCtrlState.off

  else:
    if long_control_state == LongCtrlState.off:
      if not starting_condition:
        long_control_state = LongCtrlState.stopping
      else:
        long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.stopping:
      if starting_condition:
        long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.pid:
      if should_stop:
        long_control_state = LongCtrlState.stopping

  return long_control_state

class LongControl:
  def __init__(self, CP):
    self.CP = CP
    self.soft_stop = CP.brand in SOFT_STOP_BRANDS  # dp1.0_crazy 煞停柔化（只限 Toyota）
    self.soft_stop_roll_t = 0.0  # 這次 stopping 還在滑行的時間
    self.soft_stop_held = False  # 這次 stopping 已經停住過（鎖住，不再回滑行分支）
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController(0.0, (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             rate=1 / DT_CTRL)
    self.last_output_accel = 0.0

  def reset(self):
    self.pid.reset()

  def update(self, active, CS, a_target, should_stop, accel_limits):
    """Update longitudinal control. This updates the state machine and runs a PID loop"""
    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]

    self.long_control_state = long_control_state_trans(active, self.long_control_state, should_stop,
                                                       CS.brakePressed, CS.cruiseState.standstill)
    if self.long_control_state != LongCtrlState.stopping:
      self.soft_stop_held = False
      self.soft_stop_roll_t = 0.0
    elif CS.standstill:
      self.soft_stop_held = True

    if self.long_control_state == LongCtrlState.off:
      self.reset()
      output_accel = 0.

    elif self.long_control_state == LongCtrlState.stopping and self.soft_stop and not self.soft_stop_held:
      # dp1.0_crazy 刻意分歧（移植自 Candy0707/openpilot update longcontrol.py，只限 Toyota）：
      # 還在滑行（v < 0.3 m/s、輪速未歸零）時繼續跟規劃的 a_target，減速至少 STOPPING_ROLL_MIN_DECEL，
      # 不再一進 stopping 就開環斜降，停住那一下比較柔。Toyota kp/ki 為 0，等於 min(a_target, -0.20)。
      # 完全靜止後走下一個分支（SOFT_STOP_HOLD_RATE 加深到 stopAccel），並鎖住到離開 stopping（見檔頭 3.）。
      # 其他品牌不經過這兩個分支，行為與原本相同。
      error = a_target - CS.aEgo
      output_accel = self.pid.update(error, speed=CS.vEgo, feedforward=a_target)
      self.soft_stop_roll_t += DT_CTRL
      roll_max = STOPPING_ROLL_MIN_DECEL - SOFT_STOP_ROLL_RATE * max(0.0, self.soft_stop_roll_t - SOFT_STOP_ROLL_TIMEOUT)
      output_accel = min(output_accel, max(roll_max, self.CP.stopAccel))

    elif self.long_control_state == LongCtrlState.stopping and self.soft_stop:
      # dp1.0_crazy 煞停柔化（只限 Toyota）：停住後（含之後 standstill 短暫掉回 0）以 SOFT_STOP_HOLD_RATE 加深到 stopAccel
      output_accel = self.last_output_accel
      if output_accel > self.CP.stopAccel:
        output_accel = max(self.CP.stopAccel, min(output_accel, 0.0) - SOFT_STOP_HOLD_RATE * DT_CTRL)
      self.reset()

    elif self.long_control_state == LongCtrlState.stopping:
      output_accel = self.last_output_accel
      if output_accel > self.CP.stopAccel:
        output_accel = min(output_accel, 0.0)
        # TODO: can we just go straight to stopAccel?
        output_accel -= 1.0 * DT_CTRL  # m/s^2/s while trying to stop
      self.reset()

    else:  # LongCtrlState.pid
      error = a_target - CS.aEgo
      output_accel = self.pid.update(error, speed=CS.vEgo,
                                     feedforward=a_target)

    self.last_output_accel = np.clip(output_accel, accel_limits[0], accel_limits[1])
    return self.last_output_accel
