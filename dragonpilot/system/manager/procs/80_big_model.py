from openpilot.common.hardware import PC
from openpilot.common.params import Params
from openpilot.system.manager.process import PythonProcess
from openpilot.system.manager.process_config import only_offroad

from dragonpilot.selfdrive.modeld.big_model import store


# dp - big models for the eGPU (dragonpilot/selfdrive/modeld/big_model)
def alpamayo(started: bool, params: Params, CP) -> bool:
  if not started or params.get(store.SELECTED_PARAM) not in store.ALPAMAYO_IDS:
    return False
  from openpilot.selfdrive.modeld.helpers import chestnut_present
  return store.ready_model(params) in store.ALPAMAYO_IDS and chestnut_present()


PROCS = [
  # downloads, compiles and deletes while parked; manager stops it when the car starts
  PythonProcess("big_modeld", "dragonpilot.selfdrive.modeld.big_model.big_modeld", only_offroad, enabled=not PC),
  PythonProcess("alpamayod", "openpilot.selfdrive.alpamayo.shadowd", alpamayo, enabled=not PC),
]
