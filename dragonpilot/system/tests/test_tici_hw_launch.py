import os
import subprocess
import sys
import tempfile
import unittest

from openpilot.common.basedir import BASEDIR

SCRIPT = os.path.join(BASEDIR, "dragonpilot/launch/10_tici_hw.sh")

# everything that touches the device is replaced, the fake cache lives in a temp dir
STUBS = """
source "$SCRIPT"
grep() { [ "$2" = tici ] && [ "$DEVICE" = tici ]; }
sleep() { :; }
sudo() { [ "$1" = mount ] || "$@"; }
cat() { [ "$1" = /persist/dp_dev_panda_mcu_type ] && { command cat "$TMP/cache"; return; }; command cat "$@"; }
tee() { [ "$1" = /persist/dp_dev_panda_mcu_type ] && { command tee "$TMP/cache"; return; }; command tee "$@"; }
release_usb_hub() { :; }
install_panda_udev_rule() { :; }
install_panda_uevent_helper() { :; }
fix_panda_usb_perms() { :; }
set_aux_panda() { echo AUX; }
"""
RESULT = 'echo "RESULT dos=${TICI_DOS:-0} tres=${TICI_TRES:-0} unknown=${TICI_PANDA_UNKNOWN:-0}"'

# stands in for panda_tici: PANDA is what answers as a panda, DFU what sits in the bootloader
FAKE_PANDA_TICI = """
import os

class Panda:
  def __init__(self, cli): assert os.environ.get("PANDA")
  def get_mcu_type(self): return "McuType." + os.environ["PANDA"]
  def close(self): pass

class PandaDFU:
  def __init__(self, serial): pass
  def __enter__(self): return self
  def __exit__(self, *args): pass
  @staticmethod
  def usb_list(): return ["serial"] if os.environ.get("DFU") else []
  def get_mcu_type(self): return "McuType." + os.environ["DFU"]
"""


class TestTiciHwLaunch(unittest.TestCase):
  def _run(self, cached="", **env):
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, "panda_tici.py"), "w") as f:
        f.write(FAKE_PANDA_TICI)
      if cached:
        with open(os.path.join(tmp, "cache"), "w") as f:
          f.write(cached)
      path = os.path.dirname(sys.executable) + ":" + os.environ["PATH"]
      out = subprocess.run(["bash", "-c", STUBS + "set_tici_hw\n" + RESULT], capture_output=True, encoding="utf8", cwd=tmp,
                           env={"PATH": path, "PYTHONPATH": tmp, "SCRIPT": SCRIPT, "TMP": tmp, "DEVICE": "tici", **env}).stdout
      cache = os.path.join(tmp, "cache")
      return out.strip().splitlines()[-1], open(cache).read().strip() if os.path.exists(cache) else ""

  def test_detected(self):
    assert self._run(PANDA="F4") == ("RESULT dos=1 tres=0 unknown=0", "F4")
    assert self._run(PANDA="H7") == ("RESULT dos=0 tres=1 unknown=0", "H7")

  def test_left_in_dfu(self):
    assert self._run(DFU="F4") == ("RESULT dos=1 tres=0 unknown=0", "F4")
    assert self._run(DFU="H7") == ("RESULT dos=0 tres=1 unknown=0", "H7")

  def test_nothing_found_keeps_booting_and_is_not_cached(self):
    assert self._run() == ("RESULT dos=0 tres=0 unknown=1", "")

  def test_cached(self):
    assert self._run(cached="F4") == ("RESULT dos=1 tres=0 unknown=0", "F4")

  def test_other_devices(self):
    assert self._run(DEVICE="tizi") == ("RESULT dos=0 tres=0 unknown=0", "")

  def test_pandad_only_stays_off_without_a_panda(self):
    code = "from openpilot.system.manager.process_config import managed_processes as m; print(m['pandad'].enabled, m['pandad'].module)"
    for env, expected in (({}, "True openpilot.selfdrive.pandad.pandad"),
                          ({"TICI_DOS": "1"}, "True dragonpilot.selfdrive.pandad_tici.pandad"),
                          ({"TICI_PANDA_UNKNOWN": "1"}, "False openpilot.selfdrive.pandad.pandad")):
      with self.subTest(env):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf8", env={**os.environ, **env})
        assert out.stdout.strip().endswith(expected), out.stderr


if __name__ == "__main__":
  unittest.main()
