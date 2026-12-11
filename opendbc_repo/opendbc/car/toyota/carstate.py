import copy

from opendbc.can import CANDefine, CANParser
from opendbc.car import Bus, DT_CTRL, create_button_events, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.common.filter_simple import FirstOrderFilter
from opendbc.car.interfaces import CarStateBase
from opendbc.car.toyota.values import ToyotaFlags, CAR, DBC, STEER_THRESHOLD, TSS2_CAR, RADAR_ACC_CAR, \
                                                  EPS_SCALE, UNSUPPORTED_DSU_CAR, SECOC_CAR

ButtonType = structs.CarState.ButtonEvent.Type
SteerControlType = structs.CarParams.SteerControlType

# These steering fault definitions seem to be common across LKA (torque) and LTA (angle):
# - high steer rate fault: goes to 21 or 25 for 1 frame, then 9 for 2 seconds
# - lka/lta msg drop out: goes to 9 then 11 for a combined total of 2 seconds, then 3.
#     if using the other control command, goes directly to 3 after 1.5 seconds
# - initializing: LTA can report 0 as long as STEER_TORQUE_SENSOR->STEER_ANGLE_INITIALIZING is 1,
#     and is a catch-all for LKA
TEMP_STEER_FAULTS = (0, 9, 11, 21, 25)
# - lka/lta msg drop out: 3 (recoverable)
# - prolonged high driver torque: 17 (permanent)
PERM_STEER_FAULTS = (3, 17)

# dp - 自動煞車維持：PRE_COLLISION_2 超過此週期數 (100Hz, 0.2s) 未更新即視為失效，停止轉送
PRE_COLLISION_2_MAX_AGE = 20


class CarState(CarStateBase):
  def __init__(self, CP):
    super().__init__(CP)
    can_define = CANDefine(DBC[CP.carFingerprint][Bus.pt])
    self.eps_torque_scale = EPS_SCALE[CP.carFingerprint] / 100.
    self.cluster_speed_hyst_gap = CV.KPH_TO_MS / 2.
    self.cluster_min_speed = CV.KPH_TO_MS / 2.

    if CP.flags & ToyotaFlags.SECOC.value:
      self.shifter_values = can_define.dv["GEAR_PACKET_HYBRID"]["GEAR"]
    else:
      self.shifter_values = can_define.dv["GEAR_PACKET"]["GEAR"]

    # On cars with cp.vl["STEER_TORQUE_SENSOR"]["STEER_ANGLE"]
    # the signal is zeroed to where the steering angle is at start.
    # Need to apply an offset as soon as the steering angle measurements are both received
    self.accurate_steer_angle_seen = False
    self.angle_offset = FirstOrderFilter(None, 60.0, DT_CTRL, initialized=False)
    # dp: 與 panda safety angle_meas 完全同源的量測角：STEER_TORQUE_SENSOR->STEER_ANGLE，只在非 INITIALIZING 時更新。
    # carcontroller 送 STEERING_LTA(0x191) 時以此為「當前角度」基準，見 carcontroller 註解。
    self.eps_angle_meas_deg = 0.

    self.lkas_button = 0
    self.distance_button = 0

    self.pcm_follow_distance = 0

    self.acc_type = 1
    self.lkas_hud = {}
    self.gvc = 0.0
    self.secoc_synchronization = None

    # radar filter (mainly for CHR/Camry)
    # the idea is to place a Panda in between Radar and camera/body (engine room) to block 0x343 (longitudinal)
    # depends on the firmware, we should be able to read most CAN directly from cp (not cp_cam, its empty)
    self.dp_radar_filter = bool(self.CP.flags & ToyotaFlags.RADAR_FILTER.value)

    from opendbc.car.toyota.sdsu import SDSU
    self.sdsu = SDSU(CP.flags)

    # rick - dsu_bypass from cydia2020: https://github.com/cydia2020/toyota-dsu-reroute-harness/
    # the idea is to "re-route" the DSU to Panda CAN2 (Which connects to ADAS Camera)
    # * when comma device is not available, the DSU message can still communicate with ADAS Camera, and over to car.
    # * when comma device is active, CAN message of DSU and ADAS camera will the be blocked by Panda, only forward some CAN messages over to car (from CAN0).
    self.dp_dsu_bypass = self.CP.flags & ToyotaFlags.DSU_BYPASS.value

    from opendbc.car.toyota.zss import ZSS
    self.zss = ZSS(CP.flags)

    # dp - 自動煞車維持 (Auto Brake Hold, ported from sunnypilot-candy)
    # 相機 (bus 2) 的 PRE_COLLISION_2 原始內容；功能啟用時由 carcontroller 轉送（並在保持時覆寫煞車欄位）
    self.auto_brake_hold_enabled = bool(CP.flags & ToyotaFlags.AUTO_BRAKE_HOLD.value)
    self.pre_collision_2 = {}
    self.pre_collision_2_valid = False
    self._pre_collision_2_age = PRE_COLLISION_2_MAX_AGE  # 距上次收到 PRE_COLLISION_2 的 card 週期數 (100Hz)
    # 由 carcontroller（AutoBrakeHold）寫回，card 經 carStateExt 發布給 selfdrived 產生 autoBrakeHold 事件
    self.auto_brake_hold_active = False
    # 洩壓確認用：BRAKE(0xA6).BRAKE_FORCE（目前值 / 兩次讀取間最小值）與 ESP_CONTROL.BRAKE_LIGHTS_ACC
    self.brake_force = None
    self.brake_force_min = float('inf')
    self.brake_lights_acc = False

  def update(self, can_parsers) -> structs.CarState:
    cp = can_parsers[Bus.pt]
    cp_cam = can_parsers[Bus.cam]

    ret = structs.CarState()
    if self.dp_dsu_bypass:
      cp_acc = cp_cam
    else:
      cp_acc = cp_cam if self.CP.carFingerprint in (TSS2_CAR - RADAR_ACC_CAR) else cp

    if not self.CP.flags & ToyotaFlags.SECOC.value:
      self.gvc = cp.vl["VSC1S07"]["GVC"]

    ret.doorOpen = any([cp.vl["BODY_CONTROL_STATE"]["DOOR_OPEN_FL"], cp.vl["BODY_CONTROL_STATE"]["DOOR_OPEN_FR"],
                        cp.vl["BODY_CONTROL_STATE"]["DOOR_OPEN_RL"], cp.vl["BODY_CONTROL_STATE"]["DOOR_OPEN_RR"]])
    ret.seatbeltUnlatched = cp.vl["BODY_CONTROL_STATE"]["SEATBELT_DRIVER_UNLATCHED"] != 0
    ret.parkingBrake = cp.vl["BODY_CONTROL_STATE"]["PARKING_BRAKE"] == 1

    ret.brakePressed = cp.vl["BRAKE_MODULE"]["BRAKE_PRESSED"] != 0
    ret.brakeHoldActive = cp.vl["ESP_CONTROL"]["BRAKE_HOLD_ACTIVE"] == 1

    if self.CP.flags & ToyotaFlags.SECOC.value:
      self.secoc_synchronization = copy.copy(cp.vl["SECOC_SYNCHRONIZATION"])
      ret.gasPressed = cp.vl["GAS_PEDAL"]["GAS_PEDAL_USER"] > 0
      can_gear = int(cp.vl["GEAR_PACKET_HYBRID"]["GEAR"])
    else:
      ret.gasPressed = cp.vl["PCM_CRUISE"]["GAS_RELEASED"] == 0
      can_gear = int(cp.vl["GEAR_PACKET"]["GEAR"])
      if not self.CP.flags & ToyotaFlags.DISABLE_RADAR.value or self.dp_radar_filter:
        ret.stockAeb = bool(cp_acc.vl["PRE_COLLISION"]["PRECOLLISION_ACTIVE"] and cp_acc.vl["PRE_COLLISION"]["FORCE"] < -1e-5)

    self.parse_wheel_speeds(ret,
      cp.vl["WHEEL_SPEEDS"]["WHEEL_SPEED_FL"],
      cp.vl["WHEEL_SPEEDS"]["WHEEL_SPEED_FR"],
      cp.vl["WHEEL_SPEEDS"]["WHEEL_SPEED_RL"],
      cp.vl["WHEEL_SPEEDS"]["WHEEL_SPEED_RR"],
    )
    ret.vEgoCluster = ret.vEgo * 1.015  # minimum of all the cars

    ret.standstill = abs(ret.vEgoRaw) < 1e-3

    ret.vehicleSensorsInvalid = any(cp.vl["WHEEL_SPEEDS"][f"WHEEL_SPEED_{whl}_FAULT"]
                                    for whl in ("FL", "FR", "RL", "RR"))

    ret.steeringAngleDeg = cp.vl["STEER_ANGLE_SENSOR"]["STEER_ANGLE"] + cp.vl["STEER_ANGLE_SENSOR"]["STEER_FRACTION"]
    ret.steeringRateDeg = cp.vl["STEER_ANGLE_SENSOR"]["STEER_RATE"]
    torque_sensor_angle_deg = cp.vl["STEER_TORQUE_SENSOR"]["STEER_ANGLE"]
    if not bool(cp.vl["STEER_TORQUE_SENSOR"]["STEER_ANGLE_INITIALIZING"]):
      self.eps_angle_meas_deg = torque_sensor_angle_deg

    # On some cars, the angle measurement is non-zero while initializing
    if abs(torque_sensor_angle_deg) > 1e-3 and not bool(cp.vl["STEER_TORQUE_SENSOR"]["STEER_ANGLE_INITIALIZING"]):
      self.accurate_steer_angle_seen = True

    if self.accurate_steer_angle_seen:
      # Offset seems to be invalid for large steering angles and high angle rates
      if abs(ret.steeringAngleDeg) < 90 and abs(ret.steeringRateDeg) < 100 and cp.can_valid:
        self.angle_offset.update(torque_sensor_angle_deg - ret.steeringAngleDeg)

      if self.angle_offset.initialized:
        ret.steeringAngleOffsetDeg = self.angle_offset.x
        ret.steeringAngleDeg = torque_sensor_angle_deg - self.angle_offset.x

    ret.gearShifter = self.parse_gear_shifter(self.shifter_values.get(can_gear, None))
    ret.leftBlinker = cp.vl["BLINKERS_STATE"]["TURN_SIGNALS"] == 1
    ret.rightBlinker = cp.vl["BLINKERS_STATE"]["TURN_SIGNALS"] == 2

    ret.steeringTorque = cp.vl["STEER_TORQUE_SENSOR"]["STEER_TORQUE_DRIVER"]
    ret.steeringTorqueEps = cp.vl["STEER_TORQUE_SENSOR"]["STEER_TORQUE_EPS"] * self.eps_torque_scale
    # we could use the override bit from dbc, but it's triggered at too high torque values
    ret.steeringPressed = abs(ret.steeringTorque) > STEER_THRESHOLD

    if self.zss.enabled:
      self.zss.set_values(can_parsers[Bus.zss])
      ret.steeringAngleDeg = self.zss.get_steering_angle_deg(cp.vl["PCM_CRUISE"]["CRUISE_ACTIVE"], ret.steeringAngleDeg)

    # Check EPS LKA/LTA fault status
    ret.steerFaultTemporary = cp.vl["EPS_STATUS"]["LKA_STATE"] in TEMP_STEER_FAULTS
    ret.steerFaultPermanent = cp.vl["EPS_STATUS"]["LKA_STATE"] in PERM_STEER_FAULTS

    # dp: TOYOTA_COROLLA_TSS2 動態 Torque/Angle 熱切換時，CP.steerControlType 恆為 torque，
    # 原本完全不看 LTA_STATE → 切到 Angle 主控時若 EPS 拒收 LTA（LTA_STATE=3/9/11…），
    # openpilot 會以為還在轉向、實際上方向盤沒人控制（LKA 在 Angle 主控時被歸零）。
    # 因此動態車型也把 LTA_STATE 故障併入。前提是 carcontroller 已修好「非作動時 0x191 被 panda 擋掉」，
    # 否則方向盤 >90° 開機會直接變成 steerUnavailable（Candy0707 sptest/update 分支 commit 90c40f24 + fb320c08 的實際案例）。
    if self.CP.steerControlType == SteerControlType.angle or self.CP.carFingerprint == CAR.TOYOTA_COROLLA_TSS2:
      ret.steerFaultTemporary = ret.steerFaultTemporary or cp.vl["EPS_STATUS"]["LTA_STATE"] in TEMP_STEER_FAULTS
      ret.steerFaultPermanent = ret.steerFaultPermanent or cp.vl["EPS_STATUS"]["LTA_STATE"] in PERM_STEER_FAULTS

      # Lane Tracing Assist control is unavailable (EPS_STATUS->LTA_STATE=0) until
      # the more accurate angle sensor signal is initialized
      if not self.accurate_steer_angle_seen:
        ret.vehicleSensorsInvalid = True

    if self.CP.carFingerprint in UNSUPPORTED_DSU_CAR:
      # TODO: find the bit likely in DSU_CRUISE that describes an ACC fault. one may also exist in CLUTCH
      ret.cruiseState.available = cp.vl["DSU_CRUISE"]["MAIN_ON"] != 0
      ret.cruiseState.speed = cp.vl["DSU_CRUISE"]["SET_SPEED"] * CV.KPH_TO_MS
      cluster_set_speed = cp.vl["PCM_CRUISE_ALT"]["UI_SET_SPEED"]
    else:
      ret.accFaulted = cp.vl["PCM_CRUISE_2"]["ACC_FAULTED"] != 0
      ret.carFaultedNonCritical = cp.vl["PCM_CRUISE_SM"]["TEMP_ACC_FAULTED"] != 0
      ret.cruiseState.available = cp.vl["PCM_CRUISE_2"]["MAIN_ON"] != 0
      ret.cruiseState.speed = cp.vl["PCM_CRUISE_2"]["SET_SPEED"] * CV.KPH_TO_MS
      cluster_set_speed = cp.vl["PCM_CRUISE_SM"]["UI_SET_SPEED"]

    # UI_SET_SPEED is always non-zero when main is on, hide until first enable
    is_metric = cp.vl["BODY_CONTROL_STATE_2"]["UNITS"] in (1, 2)
    if ret.cruiseState.speed != 0:
      conversion_factor = CV.KPH_TO_MS if is_metric else CV.MPH_TO_MS
      ret.cruiseState.speedCluster = cluster_set_speed * conversion_factor

    if (self.CP.carFingerprint in TSS2_CAR and not self.CP.flags & ToyotaFlags.DISABLE_RADAR.value) or \
      self.dp_dsu_bypass:
      if not (self.CP.flags & ToyotaFlags.SDSU.value):
        self.acc_type = cp_acc.vl["ACC_CONTROL"]["ACC_TYPE"]
      ret.stockFcw = bool(cp_acc.vl["PCS_HUD"]["FCW"])

    # some TSS2 cars have low speed lockout permanently set, so ignore on those cars
    # these cars are identified by an ACC_TYPE value of 2.
    # TODO: it is possible to avoid the lockout and gain stop and go if you
    # send your own ACC_CONTROL msg on startup with ACC_TYPE set to 1
    if (self.CP.carFingerprint not in TSS2_CAR and self.CP.carFingerprint not in UNSUPPORTED_DSU_CAR) or \
       (self.CP.carFingerprint in TSS2_CAR and self.acc_type == 1):
      if self.CP.openpilotLongitudinalControl:
        ret.accFaulted = ret.accFaulted or cp.vl["PCM_CRUISE_2"]["LOW_SPEED_LOCKOUT"] == 2

    pcm_acc_status = cp.vl["PCM_CRUISE"]["CRUISE_STATE"]
    ret.cruiseState.standstill = pcm_acc_status == 7
    ret.cruiseState.enabled = bool(cp.vl["PCM_CRUISE"]["CRUISE_ACTIVE"])
    ret.cruiseState.nonAdaptive = pcm_acc_status in (1, 2, 3, 4, 5, 6)

    ret.genericToggle = bool(cp.vl["LIGHT_STALK"]["AUTO_HIGH_BEAM"])
    ret.espDisabled = cp.vl["ESP_CONTROL"]["TC_DISABLED"] != 0

    if self.CP.enableBsm:
      # --- 新增的盲點偵測邏輯開始 ---
      # 嘗試使用 BSM (後視鏡盲點指示燈) 燈光作為觸發參考，提供更準確的盲點警示
      if self.CP.flags & ToyotaFlags.SECOC.value:
        ret.leftBlindspot = (cp.vl["BSM"]["L_ADJACENT"] == 1) or (cp.vl["BSM"]["L_APPROACHING"] == 1)
        ret.rightBlindspot = (cp.vl["BSM"]["R_ADJACENT"] == 1) or (cp.vl["BSM"]["R_APPROACHING"] == 1)
      else:
        # 如果非 SECOC 車款，將盲點燈號 (L_LIGHT / R_LIGHT > 0) 加入判斷條件
        ret.leftBlindspot = (cp.vl["BSM"]["L_ADJACENT"] == 1) or (cp.vl["BSM"]["L_APPROACHING"] == 1) or (cp.vl["BSM"]["L_LIGHT"] > 0)
        ret.rightBlindspot = (cp.vl["BSM"]["R_ADJACENT"] == 1) or (cp.vl["BSM"]["R_APPROACHING"] == 1) or (cp.vl["BSM"]["R_LIGHT"] > 0)
      # --- 新增的盲點偵測邏輯結束 ---

    if self.CP.carFingerprint != CAR.TOYOTA_PRIUS_V:
      self.lkas_hud = copy.copy(cp_cam.vl["LKAS_HUD"])

    if self.CP.carFingerprint not in UNSUPPORTED_DSU_CAR:
      self.pcm_follow_distance = cp.vl["PCM_CRUISE_2"]["PCM_FOLLOW_DISTANCE"]

    buttonEvents = []
    if self.CP.carFingerprint in TSS2_CAR:
      # lkas button is wired to the camera
      prev_lkas_button = self.lkas_button
      self.lkas_button = cp_cam.vl["LKAS_HUD"]["LDA_ON_MESSAGE"]

      # Cycles between 1 and 2 when pressing the button, then rests back at 0 after ~3s
      if self.lkas_button != 0 and self.lkas_button != prev_lkas_button:
        buttonEvents.extend(create_button_events(1, 0, {1: ButtonType.lkas}) +
                            create_button_events(0, 1, {1: ButtonType.lkas}))

      if self.CP.carFingerprint not in (RADAR_ACC_CAR | SECOC_CAR):
        # distance button is wired to the ACC module (camera or radar)
        prev_distance_button = self.distance_button
        self.distance_button = cp_acc.vl["ACC_CONTROL"]["DISTANCE"]

        buttonEvents += create_button_events(self.distance_button, prev_distance_button, {1: ButtonType.gapAdjustCruise})

    elif self.sdsu.enabled:
      # The follow distance button signal as forwarded by the sdsu
      self.sdsu.update_states(can_parsers[Bus.sdsu])
      prev_distance_button = self.distance_button
      self.distance_button = self.sdsu.dist_btn

      buttonEvents += create_button_events(self.distance_button, prev_distance_button, {1: ButtonType.gapAdjustCruise})



    ret.buttonEvents = buttonEvents

    # dp - 自動煞車維持：只有功能啟用時才讀取 PRE_COLLISION_2
    # （candy 為所有 TSS2 皆讀取；RADAR_ACC 車型 bus 2 上沒有此訊息，會造成 can_valid 失效）
    if self.auto_brake_hold_enabled:
      if len(cp_cam.vl_all["PRE_COLLISION_2"]["CHECKSUM"]):
        # 本週期有收到新的 PRE_COLLISION_2
        self._pre_collision_2_age = 0
        self.pre_collision_2 = copy.copy(cp_cam.vl["PRE_COLLISION_2"])
      else:
        self._pre_collision_2_age = min(self._pre_collision_2_age + 1, PRE_COLLISION_2_MAX_AGE)
      # 新鮮度保護（candy 無此保護）：開機尚未收到、或相機停止送出時不轉送，避免轉送全 0 或過期的 PCS 內容
      self.pre_collision_2_valid = self._pre_collision_2_age < PRE_COLLISION_2_MAX_AGE
      # 洩壓確認：PCS 保持中 ESP 亮 ACC 煞車燈；ECU 接受洩壓時 BRAKE_FORCE 會短暫下降（只出現約 10 ms，取最小值）
      self.brake_lights_acc = cp.vl["ESP_CONTROL"]["BRAKE_LIGHTS_ACC"] != 0
      self.brake_force = cp.vl["BRAKE"]["BRAKE_FORCE"]
      forces = cp.vl_all["BRAKE"]["BRAKE_FORCE"]
      if len(forces):
        self.brake_force_min = min(self.brake_force_min, min(forces))

    # dp - ALKA: Toyota requires main ON to use ACC/LKA, use main as switch
    self.lkas_on = ret.cruiseState.available

    return ret

  @staticmethod
  def get_can_parsers(CP):
    pt_messages = [
      ("BLINKERS_STATE", float('nan')),
    ]

    # dp - 自動煞車維持：BRAKE(0xA6) 用來確認洩壓（ignore_alive，不影響 can_valid）
    if CP.flags & ToyotaFlags.AUTO_BRAKE_HOLD:
      pt_messages.append(("BRAKE", float('nan')))

    parsers = {
      Bus.pt: CANParser(DBC[CP.carFingerprint][Bus.pt], pt_messages, 0),
      Bus.cam: CANParser(DBC[CP.carFingerprint][Bus.pt], [], 2),
    }

    if CP.flags & ToyotaFlags.SDSU:
      parsers[Bus.sdsu] = CANParser("toyota_sdsu", [("SDSU", 100)], 0)

    # dp - 自動煞車維持：相機 (bus 2) 的 PRE_COLLISION_2，需轉送給車輛
    if CP.flags & ToyotaFlags.AUTO_BRAKE_HOLD:
      parsers[Bus.cam] = CANParser(DBC[CP.carFingerprint][Bus.pt], [("PRE_COLLISION_2", float('nan'))], 2)

    if CP.flags & ToyotaFlags.ZSS:
      parsers[Bus.zss] = CANParser("toyota_zss", [("SECONDARY_STEER_ANGLE", float('nan'))], 0)

    return parsers
