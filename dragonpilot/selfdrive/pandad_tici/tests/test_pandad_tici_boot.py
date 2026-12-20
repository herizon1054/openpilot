"""dp - C3 DOS (F4) "no panda" regression tests for pandad_tici/pandad.py.

Runs without a device, usb1 or panda_tici: those modules are stubbed, time is simulated.
Model of a DOS C3 on AGNOS 20.8:
  * after a GPIO reset the F4 re-enumerates on USB after `boot_delay` seconds
  * its new /dev/bus/usb node is root-only until AGNOS's uevent-helper sweep (`sweep_at`),
    unless pandad fixes the permissions itself
"""
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

PANDAD_PY = Path(__file__).resolve().parents[1] / "pandad.py"


class SimTimeout(BaseException):
  pass


class StartedPandad(BaseException):
  pass


class FakeWorld:
  def __init__(self, boot_delay: float, sweep_at: float, perm_ok_at_start: bool):
    self.t = 0.0
    self.boot_delay = boot_delay
    self.sweep_at = sweep_at
    self.up_at = 0.0               # panda already running at t=0 (it powered up with the SoC)
    self.node_ok = perm_ok_at_start
    self.resets = 0
    self.recovers = 0
    self.fixed_by_pandad = False

  # time
  def sleep(self, dt):
    self.t += dt

  def tick(self):
    if self.t >= self.sweep_at:   # uevent-helper sweep, later nodes get chmod by the helper
      self.node_ok = True

  # hardware
  def reset(self):
    self.resets += 1
    self.up_at = self.t + self.boot_delay
    self.node_ok = self.t >= self.sweep_at   # new node: root-only before the sweep

  def recover(self):
    self.recovers += 1
    self.reset()

  def panda_list(self):
    self.t += 0.05
    self.tick()
    if self.t < self.up_at or not self.node_ok:
      return []
    return ["0123456789abcdef01234567"]


def load_pandad(world: FakeWorld, source: str):
  usb1 = types.ModuleType("usb1")
  usb1.USBErrorNoDevice = type("USBErrorNoDevice", (Exception,), {})
  usb1.USBErrorPipe = type("USBErrorPipe", (Exception,), {})

  class FakePanda:
    def __init__(self, serial=None, *a, **k):
      if not world.panda_list():
        raise Exception("no panda")
      self.bootstub = False

    list = staticmethod(lambda usb_only=False: world.panda_list())

    def __enter__(self):
      return self

    def __exit__(self, *a):
      pass

    def is_internal(self):
      return True

    def get_version(self):
      return "DEV-sim"

    def get_signature(self):
      return b""  # == get_expected_signature() with no FW file -> no flash

    @staticmethod
    def get_signature_from_firmware(fn):
      return b""

    def get_mcu_type(self):
      raise Exception("sim")

    def get_type(self):
      return b"\x06"

    def get_usb_serial(self):
      return "0123456789abcdef01234567"

    def health(self):
      return {"heartbeat_lost": False, "som_reset_triggered": False}

    def reset(self, reconnect=True):
      # a USB reset re-enumerates: new node, root-only until the sweep (or pandad's fix).
      # The library reconnect loop cannot chmod, so it only succeeds if the node is
      # already accessible once the panda is back up.
      world.up_at = world.t + world.boot_delay
      world.node_ok = world.t >= world.sweep_at
      if reconnect:
        world.sleep(world.boot_delay)
        world.tick()
        if not world.node_ok:
          raise Exception("reconnect failed: USB node not accessible")

    def close(self):
      pass

  class FakeDFU:
    @staticmethod
    def list():
      return []  # no panda in DFU in these scenarios

  panda_tici = types.ModuleType("panda_tici")
  panda_tici.Panda = FakePanda
  panda_tici.PandaDFU = FakeDFU
  panda_tici.PandaProtocolMismatch = type("PandaProtocolMismatch", (Exception,), {})
  panda_tici.FW_PATH = "/nonexistent"

  hw = types.SimpleNamespace(reset_internal_panda=world.reset, recover_internal_panda=world.recover)
  mods = {
    "usb1": usb1,
    "panda_tici": panda_tici,
    "openpilot": types.ModuleType("openpilot"),
    "openpilot.common": types.ModuleType("openpilot.common"),
    "openpilot.common.basedir": types.SimpleNamespace(BASEDIR="/data/openpilot"),
    "openpilot.common.params": types.SimpleNamespace(Params=lambda: types.SimpleNamespace(put_bool=lambda *a, **k: None)),
    "openpilot.common.hardware": types.SimpleNamespace(COMMA_HARDWARE=True, HARDWARE=hw),
    "openpilot.common.swaglog": types.SimpleNamespace(cloudlog=types.SimpleNamespace(
      info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None,
      exception=lambda *a, **k: None, event=lambda *a, **k: None)),
  }
  saved = {k: sys.modules.get(k) for k in mods}
  sys.modules.update(mods)
  try:
    spec = importlib.util.spec_from_loader("pandad_under_test", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(source, str(PANDAD_PY), "exec"), mod.__dict__)
  finally:
    for k, v in saved.items():
      if v is None:
        sys.modules.pop(k, None)
      else:
        sys.modules[k] = v

  # simulated time; pandad starting = success
  mod.time = types.SimpleNamespace(sleep=world.sleep, monotonic=lambda: world.t)

  def fake_popen(*a, **k):
    raise StartedPandad
  mod.subprocess = types.SimpleNamespace(Popen=fake_popen, run=subprocess.run)
  mod.signal = types.SimpleNamespace(signal=lambda *a: None, SIGINT=2)

  if hasattr(mod, "fix_panda_usb_permissions"):
    def fake_fix():
      world.tick()
      if world.t >= world.up_at and not world.node_ok:
        world.node_ok = True
        world.fixed_by_pandad = True
    mod.fix_panda_usb_permissions = fake_fix
  return mod


def run_until_connected(mod, world, limit=300.0):
  # bound the simulation: blow up from inside the loop once simulated time passes the limit
  real_list = world.panda_list

  def bounded_list():
    if world.t > limit:
      raise SimTimeout
    return real_list()
  world.panda_list = bounded_list
  try:
    mod.main()
  except StartedPandad:
    return world.t
  except SimTimeout:
    return None


OLD_SOURCE = os.environ.get("PANDAD_TICI_OLD_SOURCE")  # optional: path to the pre-fix pandad.py


def new_source():
  return PANDAD_PY.read_text()


@pytest.mark.parametrize("boot_delay", [1.0, 2.5, 4.0, 6.0, 7.5])
def test_reset_loop_recovers_slow_f4(boot_delay):
  # node already accessible, panda just missing on the first look (e.g. it was mid-reset)
  w = FakeWorld(boot_delay=boot_delay, sweep_at=0.0, perm_ok_at_start=True)
  w.up_at = 0.5
  mod = load_pandad(w, new_source())
  t = run_until_connected(mod, w)
  assert t is not None, f"never connected with boot_delay={boot_delay}"


@pytest.mark.parametrize("sweep_at", [5.0, 20.0, 60.0])
@pytest.mark.parametrize("boot_delay", [2.0, 4.0, 6.0])
def test_root_only_node_before_uevent_sweep(sweep_at, boot_delay):
  # pandad starts before AGNOS's uevent-helper sweep: the F4 is up but its node is 0600 root
  w = FakeWorld(boot_delay=boot_delay, sweep_at=sweep_at, perm_ok_at_start=False)
  mod = load_pandad(w, new_source())
  t = run_until_connected(mod, w)
  assert t is not None
  assert w.fixed_by_pandad and t < sweep_at + boot_delay  # fixed by pandad itself, not by waiting for the sweep (+ first-run reset boot)
  assert w.resets == 0 and w.recovers == 0  # found on the first look, no reset at all


@pytest.mark.skipif(not OLD_SOURCE, reason="set PANDAD_TICI_OLD_SOURCE to compare with the old file")
@pytest.mark.parametrize("boot_delay", [4.0, 6.0])
def test_old_loop_never_connects_slow_f4(boot_delay):
  w = FakeWorld(boot_delay=boot_delay, sweep_at=0.0, perm_ok_at_start=True)
  w.up_at = 0.5
  mod = load_pandad(w, Path(OLD_SOURCE).read_text())
  assert run_until_connected(mod, w) is None


def test_inaccessible_panda_usb_nodes(tmp_path, monkeypatch):
  w = FakeWorld(boot_delay=1.0, sweep_at=0.0, perm_ok_at_start=True)
  mod = load_pandad(w, new_source())
  sysfs, dev = tmp_path / "sys", tmp_path / "dev"

  def add(name, vid, pid, bus, devnum, mode):
    d = sysfs / name
    d.mkdir(parents=True)
    for k, v in (("idVendor", vid), ("idProduct", pid), ("busnum", str(bus)), ("devnum", str(devnum))):
      (d / k).write_text(v + "\n")
    n = dev / f"{bus:03d}" / f"{devnum:03d}"
    n.parent.mkdir(parents=True, exist_ok=True)
    n.write_text("")
    n.chmod(mode)
    return str(n)

  f4 = add("1-1", "bbaa", "ddcc", 1, 5, 0o600)
  boot = add("1-2", "bbaa", "ddee", 1, 6, 0o600)
  dfu = add("1-3", "0483", "df11", 1, 7, 0o600)
  add("1-4", "2c7c", "0125", 1, 8, 0o600)          # modem: never touched
  add("3-1", "bbaa", "ddcc", 3, 2, 0o666)          # aux panda, already fine
  (sysfs / "usb1").mkdir()                          # root hub dir without the files

  # the container runs as root, so judge access by the mode bits like a non-root user would
  monkeypatch.setattr(mod.os, "access", lambda p, m: (os.stat(p).st_mode & 0o006) == 0o006)
  got = mod.inaccessible_panda_usb_nodes(str(sysfs / "*"), str(dev))
  assert got == [f4, boot, dfu]


def test_first_run_reset_reenumeration_never_swept():
  # uevent-helper never chmods nodes created after its sweep (sweep_at=inf):
  # the panda is found fine, but the first-run reset creates a new root-only
  # node. reconnect=True inside the library can never open it, so pandad must
  # reset without reconnecting and wait with its own permission fix instead.
  w = FakeWorld(boot_delay=2.0, sweep_at=float("inf"), perm_ok_at_start=True)
  mod = load_pandad(w, new_source())
  t = run_until_connected(mod, w)
  assert t is not None, "never connected: first-run reset loop"
  assert w.fixed_by_pandad
