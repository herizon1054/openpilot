from openpilot.common.hardware import PC
from openpilot.system.manager.process import PythonProcess
from openpilot.system.manager.process_config import only_offroad

# dp - big models for the eGPU (dragonpilot/selfdrive/modeld/big_model)
PROCS = [
  # downloads, compiles and deletes while parked; manager stops it when the car starts
  PythonProcess("big_modeld", "dragonpilot.selfdrive.modeld.big_model.big_modeld", only_offroad, enabled=not PC),
]
