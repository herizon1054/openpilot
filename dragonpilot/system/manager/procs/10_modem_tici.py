import os

from openpilot.system.manager.process import PythonProcess
from openpilot.system.manager.process_config import always_run

# dp - the comma three EG25 only does data over QMI, which the modem.py in the AGNOS image has no path for.
# TICI_DOS (exported by 10_tici_hw.sh) and not the device type: it is what the daemon's own QMI switch keys on.
PROCS = [
  PythonProcess("modem", "dragonpilot.system.hardware.modem_tici", always_run, enabled="TICI_DOS" in os.environ),
]
