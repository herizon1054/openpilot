#!/usr/bin/env python3
import os
import time
import threading

import cereal.messaging as messaging

from cereal import car, log

from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, Priority, Ratekeeper
from openpilot.common.swaglog import cloudlog, ForwardingHandler

from opendbc.car import DT_CTRL, structs
from opendbc.car.can_definitions import CanData, CanRecvCallable, CanSendCallable
from opendbc.car.carlog import carlog
from opendbc.car.fw_versions import ObdCallback
from opendbc.car.car_helpers import get_car, interfaces
from opendbc.car.values import PLATFORMS
from opendbc.car.interfaces import CarInterfaceBase, RadarInterfaceBase
from opendbc.car.toyota.values import ToyotaFlags
if "TICI_DOS" in os.environ:
  from openpilot.selfdrive.pandad_tici import can_capnp_to_list, can_list_to_can_capnp
else:
  from openpilot.selfdrive.pandad import can_capnp_to_list, can_list_to_can_capnp
from openpilot.selfdrive.car.cruise import VCruiseHelper
from opendbc.safety import ALTERNATIVE_EXPERIENCE

REPLAY = "REPLAY" in os.environ

EventName = log.OnroadEvent.EventName

# opview Auto Hold 按鈕：暫停中車速超過 30 km/h 自動恢復
OPVIEW_AUTO_HOLD_RESUME_SPEED = 30. / 3.6  # m/s

# forward
carlog.addHandler(ForwardingHandler(cloudlog))


def obd_callback(params: Params) -> ObdCallback:
  def set_obd_multiplexing(obd_multiplexing: bool):
    if params.get_bool("ObdMultiplexingEnabled") != obd_multiplexing:
      cloudlog.warning(f"Setting OBD multiplexing to {obd_multiplexing}")
      params.remove("ObdMultiplexingChanged")
      params.put_bool("ObdMultiplexingEnabled", obd_multiplexing, block=True)
      params.get_bool("ObdMultiplexingChanged", block=True)
      cloudlog.warning("OBD multiplexing set successfully")
  return set_obd_multiplexing


def can_comm_callbacks(logcan: messaging.SubSocket, sendcan: messaging.PubSocket) -> tuple[CanRecvCallable, CanSendCallable]:
  def can_recv(wait_for_one: bool = False) -> list[list[CanData]]:
    """
    wait_for_one: wait the normal logcan socket timeout for a CAN packet, may return empty list if nothing comes

    Returns: CAN packets comprised of CanData objects for easy access
    """
    ret = []
    for can in messaging.drain_sock(logcan, wait_for_one=wait_for_one):
      ret.append([CanData(msg.address, msg.dat, msg.src) for msg in can.can])
    return ret

  def can_send(msgs: list[CanData]) -> None:
    sendcan.send(can_list_to_can_capnp(msgs, msgtype='sendcan'))

  return can_recv, can_send



# dp - model selector: read the manually selected platform each time card starts
# (= every onroad start), instead of a FINGERPRINT env exported once at boot by
# launch_chffrplus.sh. The FW query still runs so carFw is logged (same as
# sunnypilot's CarPlatformBundle), which lets us add unknown FW later.
# Revert: git revert this commit (restores the boot-time FINGERPRINT/SKIP_FW_QUERY export in launch_chffrplus.sh).
def dp_selected_platform(params: Params) -> str:
  try:
    model = params.get("dp_dev_model_selected")
  except Exception:
    return ""
  if isinstance(model, bytes):
    model = model.decode("utf-8", "ignore")
  model = (model or "").strip()
  if not model or model == "0":
    return ""
  if model not in PLATFORMS:
    cloudlog.warning(f"dp: dp_dev_model_selected={model!r} is not a known platform, ignoring it")
    return ""
  return model

class Car:
  CI: CarInterfaceBase
  RI: RadarInterfaceBase
  CP: car.CarParams

  def __init__(self, CI=None, RI=None) -> None:
    self.can_sock = messaging.sub_sock('can', timeout=20)
    self.sm = messaging.SubMaster(['pandaStates', 'carControl', 'onroadEvents'])
    self.pm = messaging.PubMaster(['sendcan', 'carState', 'carParams', 'carOutput', 'liveTracks', 'carStateExt'])

    self.can_rcv_cum_timeout_counter = 0

    self.CC_prev = car.CarControl.new_message()
    self.CS_prev = car.CarState.new_message()
    self.initialized_prev = False

    self.last_actuators_output = structs.CarControl.Actuators()

    self.params = Params()

    self.can_callbacks = can_comm_callbacks(self.can_sock, self.pm.sock['sendcan'])

    is_release = self.params.get_bool("IsReleaseBranch")

    dp_params = 0

    if CI is None:
      # wait for one pandaState and one CAN packet
      print("Waiting for CAN messages...")
      while True:
        can = messaging.recv_one_retry(self.can_sock)
        if len(can.can) > 0:
          break

      alpha_long_allowed = self.params.get_bool("AlphaLongitudinalEnabled")
      num_pandas = len(messaging.recv_one_retry(self.sm.sock['pandaStates']).pandaStates)

      cached_params = None
      cached_params_raw = self.params.get("CarParamsCache")
      if cached_params_raw is not None:
        with car.CarParams.from_bytes(cached_params_raw) as _cached_params:
          cached_params = _cached_params

      if self.params.get_bool("dp_lat_alka"):
        dp_params |= structs.DPFlags.LatALKA

      if self.params.get_bool("dp_toyota_door_auto_lock_unlock"):
        dp_params |= structs.DPFlags.ToyotaLockCtrl

      if self.params.get_bool("dp_toyota_tss1_sng"):
        dp_params |= structs.DPFlags.ToyotaTSS1SnG

      if self.params.get_bool("dp_toyota_stock_lon"):
        dp_params |= structs.DPFlags.ToyotaStockLon

      # dp - 豐田自動煞車維持 (Auto Brake Hold): 0 = OFF, 1 = ON, 2 = SPEED
      dp_toyota_auto_brake_hold = self.params.get("dp_toyota_auto_brake_hold", return_default=True) or 0
      if int(dp_toyota_auto_brake_hold) > 0:
        dp_params |= structs.DPFlags.ToyotaAutoBrakeHold
      if int(dp_toyota_auto_brake_hold) == 2:
        dp_params |= structs.DPFlags.ToyotaAutoBrakeHoldSpeed

      if self.params.get_bool("dp_vag_a0_sng"):
        dp_params |= structs.DPFlags.VagA0SnG

      if self.params.get_bool("dp_vag_avoid_eps_lockout"):
        dp_params |= structs.DPFlags.VagAvoidEPSLockout

      if self.params.get_bool("dp_honda_nidec_stock_long"):
        dp_params |= structs.DPFlags.HondaNidecStockLong

      dp_fingerprint = dp_selected_platform(self.params)
      if dp_fingerprint:
        cloudlog.warning(f"dp: using manually selected platform {dp_fingerprint}")
      self.CI = get_car(*self.can_callbacks, obd_callback(self.params), alpha_long_allowed, is_release, num_pandas, dp_params, cached_params,
                        dp_fingerprint=dp_fingerprint)
      self.RI = interfaces[self.CI.CP.carFingerprint].RadarInterface(self.CI.CP)
      self.CP = self.CI.CP

      # continue onto next fingerprinting step in pandad
      self.params.put_bool("FirmwareQueryDone", True, block=True)
    else:
      self.CI, self.CP = CI, CI.CP
      self.RI = RI

    if self.params.get_bool("dp_lon_ext_radar"):
      from opendbc.car.radar_interface import RadarInterface
      self.RI = RadarInterface(self.CI.CP)

    self.CP.alternativeExperience = 0
    # dp - ALKA: set alternative experience flag if ALKA is enabled
    if dp_params & structs.DPFlags.LatALKA:
      self.CP.alternativeExperience |= ALTERNATIVE_EXPERIENCE.ALKA

    openpilot_enabled_toggle = self.params.get_bool("OpenpilotEnabledToggle")
    controller_available = self.CI.CC is not None and openpilot_enabled_toggle and not self.CP.dashcamOnly
    self.CP.passive = not controller_available or self.CP.dashcamOnly
    if self.CP.passive:
      safety_config = structs.CarParams.SafetyConfig()
      safety_config.safetyModel = structs.CarParams.SafetyModel.noOutput
      self.CP.safetyConfigs = [safety_config]

    if self.CP.secOcRequired:
      # Copy user key if available
      try:
        with open("/cache/params/SecOCKey") as f:
          user_key = f.readline().strip()
          if len(user_key) == 32:
            self.params.put("SecOCKey", user_key, block=True)
      except Exception:
        pass

      secoc_key = self.params.get("SecOCKey")
      if secoc_key is not None:
        saved_secoc_key = bytes.fromhex(secoc_key.strip())
        if len(saved_secoc_key) == 16:
          self.CP.secOcKeyAvailable = True
          self.CI.CS.secoc_key = saved_secoc_key
          if controller_available:
            self.CI.CC.secoc_key = saved_secoc_key
        else:
          cloudlog.warning("Saved SecOC key is invalid")

    # Write previous route's CarParams
    prev_cp = self.params.get("CarParamsPersistent")
    if prev_cp is not None:
      self.params.put("CarParamsPrevRoute", prev_cp, block=True)

    # Write CarParams for controls and radard
    cp_bytes = self.CP.to_bytes()
    self.params.put("CarParams", cp_bytes, block=True)
    self.params.put("CarParamsCache", cp_bytes)
    self.params.put("CarParamsPersistent", cp_bytes)

    self.v_cruise_helper = VCruiseHelper(self.CP)
    self.v_cruise_helper.set_short_press_step(self.params.get("dp_hkg_cruise_step", return_default=True))

    self.is_metric = self.params.get_bool("IsMetric")
    self.experimental_mode = self.params.get_bool("ExperimentalMode")

    # opview Auto Hold 按鈕：上次寫入 OpviewAutoHoldState 的值（-1 = 尚未寫入）
    self.opview_auto_hold_state = -1
    # 暫停旗標：params_thread 寫入，card 主迴圈在 CI.apply 前讀取（不修改 opendbc）
    self.opview_auto_hold_paused = False

    # card is driven by can recv, expected at 100Hz
    self.rk = Ratekeeper(100, print_delay_threshold=None)

  def state_update(self) -> tuple[car.CarState, structs.RadarDataT | None]:
    """carState update loop, driven by can"""

    can_strs = messaging.drain_sock_raw(self.can_sock, wait_for_one=True)
    can_list = can_capnp_to_list(can_strs)

    # Update carState from CAN
    CS = self.CI.update(can_list)

    # Update radar tracks from CAN
    RD: structs.RadarDataT | None = self.RI.update(can_list)

    self.sm.update(0)

    can_rcv_valid = len(can_strs) > 0

    # Check for CAN timeout
    if not can_rcv_valid:
      self.can_rcv_cum_timeout_counter += 1

    if can_rcv_valid and REPLAY:
      self.can_log_mono_time = messaging.log_from_bytes(can_strs[0]).logMonoTime

    self.v_cruise_helper.update_v_cruise(CS, self.sm['carControl'].enabled, self.is_metric)
    if self.sm['carControl'].enabled and not self.CC_prev.enabled:
      # Use CarState w/ buttons from the step selfdrived enables on
      self.v_cruise_helper.initialize_v_cruise(self.CS_prev, self.experimental_mode)

    # TODO: mirror the carState.cruiseState struct?
    CS.vCruise = float(self.v_cruise_helper.v_cruise_kph)
    CS.vCruiseCluster = float(self.v_cruise_helper.v_cruise_cluster_kph)

    return CS, RD

  def state_publish(self, CS: car.CarState, RD: structs.RadarDataT | None):
    """carState and carParams publish loop"""

    # carParams - logged every 50 seconds (> 1 per segment)
    if self.sm.frame % int(50. / DT_CTRL) == 0:
      cp_send = messaging.new_message('carParams')
      cp_send.valid = True
      cp_send.carParams = self.CP
      self.pm.send('carParams', cp_send)

    # publish new carOutput
    co_send = messaging.new_message('carOutput')
    co_send.valid = self.sm.all_checks(['carControl'])
    co_send.carOutput.actuatorsOutput = self.last_actuators_output
    self.pm.send('carOutput', co_send)

    # kick off controlsd step while we actuate the latest carControl packet
    cs_send = messaging.new_message('carState')
    cs_send.valid = CS.canValid
    cs_send.carState = CS
    cs_send.carState.canErrorCounter = self.can_rcv_cum_timeout_counter
    cs_send.carState.cumLagMs = -self.rk.remaining * 1000.
    self.pm.send('carState', cs_send)

    # dp - ALKA: publish lkas_on state from carstate
    cs_ext = messaging.new_message('carStateExt')
    cs_ext.valid = CS.canValid
    cs_ext.carStateExt.lkasOn = getattr(self.CI.CS, 'lkas_on', False)
    # dp - 豐田自動煞車維持：由 carcontroller 寫回 CarState 物件的保持狀態
    cs_ext.carStateExt.autoBrakeHoldActive = getattr(self.CI.CS, 'auto_brake_hold_active', False)
    self.pm.send('carStateExt', cs_ext)

    if RD is not None:
      tracks_msg = messaging.new_message('liveTracks')
      tracks_msg.valid = not any(RD.errors.to_dict().values())
      tracks_msg.liveTracks = RD
      self.pm.send('liveTracks', tracks_msg)

  def controls_update(self, CS: car.CarState, CC: car.CarControl):
    """control update loop, driven by carControl"""

    if not self.initialized_prev:
      # Initialize CarInterface, once controls are ready
      # TODO: this can make us miss at least a few cycles when doing an ECU knockout
      self.CI.init(self.CP, *self.can_callbacks)
      # signal pandad to switch to car safety mode
      self.params.put_bool("ControlsReady", True)

    if self.sm.all_alive(['carControl']):
      # send car controls over can
      now_nanos = self.can_log_mono_time if REPLAY else int(time.monotonic() * 1e9)
      self.opview_auto_hold_apply()
      self.last_actuators_output, can_sends = self.CI.apply(CC, now_nanos)
      self.pm.send('sendcan', can_list_to_can_capnp(can_sends, msgtype='sendcan', valid=CS.canValid))

      self.CC_prev = CC

  def step(self):
    CS, RD = self.state_update()

    self.state_publish(CS, RD)

    initialized = (not any(e.name == EventName.selfdriveInitializing for e in self.sm['onroadEvents']) and
                   self.sm.seen['onroadEvents'])
    if not self.CP.passive and initialized:
      self.controls_update(CS, self.sm['carControl'])

    self.initialized_prev = initialized
    self.CS_prev = CS

  def opview_auto_hold_apply(self):
    """opview Auto Hold 暫停（card 主迴圈，每次 CI.apply 前呼叫，100 Hz；不修改 opendbc）
    暫停中把 carcontroller 的 AutoBrakeHold 狀態機歸零（IDLE、計數 0）。
    AutoBrakeHold.update 每 2 frame（50 Hz）才跑，每次跑之前都已被歸零 → 計數永遠到不了 BRAKE_HOLD_TIMER，不會進入保持；
    原本保持中則下一次就變成未保持（PRE_COLLISION_2 改回原樣轉送）→ 立即放開。
    注意：不能用 enabled=False 來暫停 —— 那樣 openpilot 會停止轉送 0x344，而停車時 panda 已擋掉相機原始訊息。"""
    if not self.opview_auto_hold_paused:
      return
    abh = getattr(getattr(self.CI, 'CC', None), 'auto_brake_hold', None)
    if abh is not None:
      abh.state = 0   # BRAKE_HOLD_IDLE（opendbc/car/toyota/auto_brake_hold.py）
      abh.counter = 0

  def opview_auto_hold_update(self):
    """opview Auto Hold 按鈕（10 Hz，在 params_thread 執行）
    讀 OpviewAutoHoldPaused → self.opview_auto_hold_paused（由主迴圈套用）；
    回報實際狀態到 OpviewAutoHoldState（只在變化時寫入）：bit0 可用、bit1 已暫停、bit2 保持中（真的送出 -2.0 保持指令）"""
    abh = getattr(getattr(self.CI, 'CC', None), 'auto_brake_hold', None)
    # 僅限豐田 TSS2（interface 判定合格時才有 AUTO_BRAKE_HOLD flag；這裡再明確檢查一次 TSS2）
    is_tss2 = self.CP.brand == "toyota" and bool(self.CP.flags & ToyotaFlags.TSS2)
    available = bool(is_tss2 and abh is not None and abh.enabled)
    paused = available and self.params.get_bool("OpviewAutoHoldPaused")
    if paused and self.CS_prev.vEgo > OPVIEW_AUTO_HOLD_RESUME_SPEED:
      # 暫停中車速超過 30 km/h → 自動恢復（清除暫停旗標，opview 按鈕回到紅色）
      self.params.put_bool("OpviewAutoHoldPaused", False)
      paused = False
      cloudlog.info("opview auto hold: auto resumed above 30 km/h")
    self.opview_auto_hold_paused = paused
    holding = available and not paused and bool(getattr(self.CI.CS, 'auto_brake_hold_active', False))
    state = int(available) | (int(paused) << 1) | (int(holding) << 2)
    if state != self.opview_auto_hold_state:
      self.params.put("OpviewAutoHoldState", state)
      self.opview_auto_hold_state = state

  def params_thread(self, evt):
    while not evt.is_set():
      self.is_metric = self.params.get_bool("IsMetric")
      self.v_cruise_helper.set_short_press_step(self.params.get("dp_hkg_cruise_step", return_default=True))
      self.experimental_mode = self.params.get_bool("ExperimentalMode") and self.CP.openpilotLongitudinalControl
      try:
        self.opview_auto_hold_update()
      except Exception:
        cloudlog.exception("opview auto hold update failed")
      time.sleep(0.1)

  def card_thread(self):
    e = threading.Event()
    t = threading.Thread(target=self.params_thread, args=(e, ))
    try:
      t.start()
      while True:
        self.step()
        self.rk.monitor_time()
    finally:
      e.set()
      t.join()


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  car = Car()
  car.card_thread()


if __name__ == "__main__":
  main()
