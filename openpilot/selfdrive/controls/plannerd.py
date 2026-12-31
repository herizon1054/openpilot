#!/usr/bin/env python3
from opendbc.car.structs import car
from openpilot.common.params import Params
from openpilot.common.realtime import Priority, config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.ldw import LaneDepartureWarning
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
import openpilot.cereal.messaging as messaging
from dragonpilot.selfdrive.controls.lib.dp_lon_params import DP_LON, DP_LON_PARAMS_KEYS


def main():
  config_realtime_process(6, Priority.CTRL_LOW)

  cloudlog.info("plannerd is waiting for CarParams")
  params = Params()
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("plannerd got CarParams: %s", CP.brand)

  # dp - fill the lon param state the planner reads. Keys come from the generated
  # DP_LON_PARAMS_KEYS, so features declare params in their own settings file instead
  # of patching this function.
  DP_LON.update({k: params.get_bool(k) for k in DP_LON_PARAMS_KEYS})

  ldw = LaneDepartureWarning()
  longitudinal_planner = LongitudinalPlanner(CP)
  pm = messaging.PubMaster(['longitudinalPlan', 'driverAssistance', 'longitudinalPlanExt'])  # dp - traffic stop state
  sm = messaging.SubMaster(['carControl', 'carState', 'controlsState', 'radarState', 'modelV2', 'selfdriveState', 'vehicleParameters',
                            'liveMapDataSP'],  # dp - 動態 E2E（OSM）；沒開功能 / 地圖程式掛掉都不能影響 plan 的 valid
                           poll='modelV2', ignore_alive=['liveMapDataSP'], ignore_avg_freq=['liveMapDataSP'], ignore_valid=['liveMapDataSP'])

  while True:
    sm.update()
    if sm.updated['modelV2']:
      longitudinal_planner.update(sm)
      longitudinal_planner.publish(sm, pm)

      ldw.update(sm.frame, sm['modelV2'], sm['carState'], sm['carControl'])
      msg = messaging.new_message('driverAssistance')
      msg.valid = sm.all_checks()
      msg.driverAssistance.leftLaneDeparture = ldw.left
      msg.driverAssistance.rightLaneDeparture = ldw.right
      pm.send('driverAssistance', msg)


if __name__ == "__main__":
  main()
