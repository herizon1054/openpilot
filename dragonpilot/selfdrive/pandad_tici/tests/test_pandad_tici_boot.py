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
  def __init__(self, boot_delay: float, sweep_at: float, perm_ok_at_start: bool,
               fw_sig: bytes = b"", expected_sig: bytes = b"",
               reject_app_until_dev_bootstub: bool = False):
    self.t = 0.0
    self.boot_delay = boot_delay
    self.sweep_at = sweep_at
    self.up_at = 0.0               # panda already running at t=0 (it powered up with the SoC)
    self.node_ok = perm_ok_at_start
    self.resets = 0
    self.recovers = 0
    self.flashes = 0
    self.dfu_recovers = 0
    self.fixed_by_pandad = False
    self.fw_sig = fw_sig
    self.expected_sig = expected_sig
    self.bootstub = False
    self.in_dfu = False
    self.dev_bootstub = not reject_app_until_dev_bootstub

  # time
  def sleep(self, dt):
    self.t += dt

  def tick(self):
    if self.t >= self.sweep_at:   # uevent-helper sweep (note: real AGNOS 20.8 sweeps to 0664, modeled by sweep_at=inf)
      self.node_ok = True

  # hardware
  def reset(self):
    self.resets += 1
    self.in_dfu = False
    self.bootstub = False
    self.up_at = self.t + self.boot_delay
    self.node_ok = self.t >= self.sweep_at   # new node: root-only/0664 before the sweep

  def recover(self):
    self.recovers += 1
    self.in_dfu = True
    self.bootstub = False
    self.up_at = self.t + self.boot_delay
    self.node_ok = self.t >= self.sweep_at

  def panda_list(self):
    self.t += 0.05
    self.tick()
    if self.in_dfu or self.t < self.up_at or not self.node_ok:
      return []
    return ["0123456789abcdef01234567"]

  def dfu_list(self):
    self.t += 0.05
    self.tick()
    if not self.in_dfu or self.t < self.up_at or not self.node_ok:
      return []
    return ["DFU012345678"]


def load_pandad(world: FakeWorld, source: str):
  usb1 = types.ModuleType("usb1")
  usb1.USBErrorNoDevice = type("USBErrorNoDevice", (Exception,), {})
  usb1.USBErrorPipe = type("USBErrorPipe", (Exception,), {})

  class FakePanda:
    def __init__(self, serial=None, *a, **k):
      if not world.panda_list():
        raise Exception("no panda")
      self.bootstub = world.bootstub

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
      return world.fw_sig

    @staticmethod
    def get_signature_from_firmware(fn):
      return world.expected_sig

    def get_mcu_type(self):
      return types.SimpleNamespace(config=types.SimpleNamespace(app_fn="panda.bin.signed"))

    def get_type(self):
      return b"\x06"

    def get_usb_serial(self):
      return "0123456789abcdef01234567"

    def get_dfu_serial(self):
      return "DFU012345678"

    def health(self):
      return {"heartbeat_lost": False, "som_reset_triggered": False}

    def reset(self, enter_bootstub=False, enter_bootloader=False, reconnect=True):
      # a USB reset re-enumerates: new node, root-only/0664 until the sweep (or pandad's fix).
      # The library reconnect loop cannot chmod, so it only succeeds if the node is
      # already accessible once the panda is back up.
      world.up_at = world.t + world.boot_delay
      world.node_ok = world.t >= world.sweep_at
      world.in_dfu = enter_bootloader
      world.bootstub = enter_bootstub
      if not enter_bootloader and reconnect:
        world.sleep(world.boot_delay)
        world.tick()
        if not world.node_ok:
          raise Exception("reconnect failed: USB node not accessible")
        self.bootstub = world.bootstub

    def flash(self, reconnect=True):
      if not self.bootstub:
        self.reset(enter_bootstub=True, reconnect=True)
      world.flashes += 1
      world.fw_sig = world.expected_sig
      world.up_at = world.t + world.boot_delay
      world.node_ok = world.t >= world.sweep_at
      # old release-only bootstub rejects debug-signed app and stays in bootstub
      world.bootstub = not world.dev_bootstub
      if reconnect:
        world.sleep(world.boot_delay)
        world.tick()
        if not world.node_ok:
          raise Exception("reconnect failed: USB node not accessible")
        self.bootstub = world.bootstub

    def close(self):
      pass

  class FakeDFU:
    def __init__(self, serial):
      if serial not in world.dfu_list():
        raise Exception(f"failed to open DFU {serial}")

    def __enter__(self):
      return self

    def __exit__(self, *a):
      pass

    def recover(self):
      world.dfu_recovers += 1
      world.dev_bootstub = True
      world.in_dfu = False
      world.bootstub = True
      world.fw_sig = b""
      world.up_at = world.t + world.boot_delay
      world.node_ok = world.t >= world.sweep_at

    @staticmethod
    def list():
      return world.dfu_list()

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


@pytest.mark.parametrize("boot_delay", [1.0, 2.5, 4.0, 6.0, 7.5, 9.6, 14.0])
def test_reset_loop_recovers_slow_f4(boot_delay):
  # node already accessible, panda just missing on the first look (e.g. it was mid-reset)
  w = FakeWorld(boot_delay=boot_delay, sweep_at=0.0, perm_ok_at_start=True)
  w.up_at = 0.5
  mod = load_pandad(w, new_source())
  t = run_until_connected(mod, w)
  assert t is not None, f"never connected with boot_delay={boot_delay}"


@pytest.mark.parametrize("late", [20.0, 40.0, 60.0])
def test_late_panda_without_usable_dfu(late):
  # the panda only shows up on USB after `late` seconds and never enumerates in DFU:
  # DFU must be tried once, then normal resets must resume (">= 3" kept it in DFU forever)
  w = FakeWorld(boot_delay=3.0, sweep_at=0.0, perm_ok_at_start=True)
  w.up_at = late
  real_list = w.panda_list

  def late_list():
    if w.t < late:
      w.t += 0.05
      return []
    return real_list()
  w.panda_list = late_list
  w.dfu_list = lambda: (w.sleep(0.05), [])[1]
  mod = load_pandad(w, new_source())
  assert run_until_connected(mod, w) is not None
  assert w.recovers <= 1


@pytest.mark.parametrize("sweep_at", [5.0, 20.0, 60.0])
@pytest.mark.parametrize("boot_delay", [2.0, 4.0, 6.0])
def test_root_only_node_before_uevent_sweep(sweep_at, boot_delay):
  # pandad starts before AGNOS's uevent-helper sweep: the F4 is up but its node is 0600/0664 root
  w = FakeWorld(boot_delay=boot_delay, sweep_at=sweep_at, perm_ok_at_start=False)
  mod = load_pandad(w, new_source())
  t = run_until_connected(mod, w)
  assert t is not None
  assert w.fixed_by_pandad and t < sweep_at + boot_delay + 1.0  # fixed by pandad itself (+ reset settle/boot)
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
  boot = add("1-2", "bbaa", "ddee", 1, 6, 0o664)    # AGNOS 20.8 uevent_helper sets 0664 (read-only for comma)
  dfu = add("1-3", "0483", "df11", 1, 7, 0o664)
  add("1-4", "2c7c", "0125", 1, 8, 0o600)          # modem: never touched
  add("3-1", "bbaa", "ddcc", 3, 2, 0o666)          # aux panda, already fine
  (sysfs / "usb1").mkdir()                          # root hub dir without the files

  # the container runs as root, so judge access by the mode bits like a non-root user would
  monkeypatch.setattr(mod.os, "access", lambda p, m: (os.stat(p).st_mode & 0o006) == 0o006)
  got = mod.inaccessible_panda_usb_nodes(str(sysfs / "*"), str(dev))
  assert got == [f4, boot, dfu]


def test_first_run_reset_reenumeration_never_swept():
  # AGNOS 20.8 uevent_helper only sets 0664 (sweep_at=inf for R+W):
  # the panda is found fine, but the first-run reset creates a new 0664 node.
  # reconnect=True inside the library can never open it, so pandad must reset
  # without reconnecting and wait with its own permission fix instead.
  w = FakeWorld(boot_delay=2.0, sweep_at=float("inf"), perm_ok_at_start=True)
  mod = load_pandad(w, new_source())
  t = run_until_connected(mod, w)
  assert t is not None, "never connected: first-run reset loop"
  assert w.fixed_by_pandad


def test_firmware_flash_reenumeration_on_0664_nodes():
  # Outdated firmware on AGNOS 20.8 (0664 on every re-enumeration):
  # app -> enter bootstub (new 0664 node) -> flash -> app (new 0664 node) -> first-run reset (new 0664 node).
  w = FakeWorld(boot_delay=2.0, sweep_at=float("inf"), perm_ok_at_start=False,
                fw_sig=b"\x01" * 128, expected_sig=b"\x02" * 128)
  mod = load_pandad(w, new_source())
  t = run_until_connected(mod, w)
  assert t is not None, "never connected: flash re-enumeration failed on 0664 node"
  assert w.flashes == 1
  assert w.dfu_recovers == 0
  assert w.fixed_by_pandad


def test_old_release_bootstub_dfu_recover_on_0664_nodes():
  # Early C3 DOS with release-only bootstub that rejects debug-signed app:
  # flash -> stays in bootstub -> DFU recover (0483:df11 as 0664 node) -> dev bootstub -> flash -> app.
  w = FakeWorld(boot_delay=2.0, sweep_at=float("inf"), perm_ok_at_start=False,
                fw_sig=b"\x01" * 128, expected_sig=b"\x02" * 128,
                reject_app_until_dev_bootstub=True)
  mod = load_pandad(w, new_source())
  t = run_until_connected(mod, w)
  assert t is not None, "never connected: DFU bootstub recovery failed on 0664 node"
  assert w.dfu_recovers == 1
  assert w.flashes == 2
  assert w.fixed_by_pandad


def _load_real_panda_tici():
  """Load panda_tici.python with minimal stubs (no hardware, usb1, or opendbc required)."""
  repo_root = Path(__file__).resolve().parents[4]
  panda_tici_init = repo_root / "panda_tici" / "python" / "__init__.py"
  usb1 = types.ModuleType("usb1")
  usb1.ENDPOINT_IN = 0x80
  usb1.ENDPOINT_OUT = 0x00
  usb1.TYPE_VENDOR = 0x40
  usb1.RECIPIENT_DEVICE = 0x00
  usb1.USBErrorIO = type("USBErrorIO", (Exception,), {})
  usb1.USBErrorOverflow = type("USBErrorOverflow", (Exception,), {})

  opendbc_structs = types.SimpleNamespace(
    CarParams=types.SimpleNamespace(SafetyModel=types.SimpleNamespace(silent=0))
  )
  stub_mods = {
    "usb1": usb1,
    "opendbc": types.ModuleType("opendbc"),
    "opendbc.car": types.ModuleType("opendbc.car"),
    "opendbc.car.structs": opendbc_structs,
  }
  saved_sys_path = list(sys.path)
  saved_mods = {k: sys.modules.get(k) for k in list(stub_mods) + [
    "panda_tici", "panda_tici.python", "panda_tici.python.base", "panda_tici.python.constants",
    "panda_tici.python.dfu", "panda_tici.python.spi", "panda_tici.python.usb", "panda_tici.python.utils",
  ]}
  sys.path.insert(0, str(repo_root))
  sys.modules.update(stub_mods)
  try:
    for k in list(sys.modules):
      if k == "panda_tici" or k.startswith("panda_tici."):
        sys.modules.pop(k, None)
    assert panda_tici_init.exists()
    mod = importlib.import_module("panda_tici.python")
    return mod
  finally:
    sys.path[:] = saved_sys_path
    for k, v in saved_mods.items():
      if v is None:
        sys.modules.pop(k, None)
      else:
        sys.modules[k] = v


@pytest.mark.parametrize("bcd_hw_type,expected_type", [
  (None, b"\xff\x00\xc1\x3e\xde\xad\xd0\x0d\x00\x00\x00\x00"),   # Case A: oldest C3 bootstub -> assume F4
  (b"\x06", b"\x06"),                                            # Case B: bcdDevice=0x0600 -> DOS (F4)
  (b"\x05", b"\x06"),                                            # Case B: bcdDevice=0x0500 (UNO/Lite) -> DOS (F4)
])
def test_panda_tici_old_bootstub_bcd_no_nameerror(bcd_hw_type, expected_type):
  mod = _load_real_panda_tici()
  Panda = mod.Panda
  McuType = mod.McuType

  class FakeHandle:
    def __init__(self):
      self.bcd_hw_type = bcd_hw_type

    def controlRead(self, req_type, req, val, idx, length, timeout=0):
      if req == 0xc1:
        return bytearray(b"\xff\x00\xc1\x3e\xde\xad\xd0\x0d\x00\x00\x00\x00")
      return bytearray(b"\x00\x00\x00")

    def controlWrite(self, *a, **k):
      pass

    def close(self):
      pass

  p = object.__new__(Panda)
  p._disable_checks = False
  p._handle_open = False
  p._context = None
  p._connect_serial = "0123456789abcdef01234567"
  p._can_speed_kbps = 500
  p.usb_connect = lambda serial, claim=True, no_error=False: (None, FakeHandle(), "0123456789abcdef01234567", True)
  p.spi_connect = lambda serial, ignore_version=False: (None, None, None, False)

  p.connect(claim=False, wait=False)
  assert p.get_mcu_type() == McuType.F4
  assert p.get_type() == expected_type


def test_panda_tici_reconnect_is_bounded():
  # Previously reconnect() called connect(claim=False, wait=True), which spun forever
  # when the USB node was inaccessible (0664) and SPI was absent (C3 DOS).
  mod = _load_real_panda_tici()
  Panda = mod.Panda

  calls = 0
  p = object.__new__(Panda)
  p._handle_open = False
  p._context = None
  p._connect_serial = "0123456789abcdef01234567"

  def fail_usb(serial, claim=True, no_error=False):
    nonlocal calls
    calls += 1
    if calls > 200:
      raise AssertionError("reconnect() spun in an infinite wait=True loop")
    return None, None, None, False

  p.usb_connect = fail_usb
  p.spi_connect = lambda serial, ignore_version=False: (None, None, None, False)

  orig_sleep = mod.time.sleep
  mod.time.sleep = lambda dt: None
  try:
    with pytest.raises(Exception, match="reconnect failed"):
      p.reconnect()
  finally:
    mod.time.sleep = orig_sleep

  assert calls == 150

