"""
dp - is the eGPU usable: its USB port, its PCIe link and its speed.

The bridge (ASM2464) shows up on USB as soon as the cable is in. The GPU behind it only works once its PCIe link is up,
which waits for the 12 V supply, and that comes at a different moment in every car. Both waits follow chx2025/openpilot4
dpegpu02 (dragonpilot/egpu/usb.py) and zoompilot's chestnut/flash.py.
"""
import ctypes
import fcntl
import os
import subprocess
import time
from pathlib import Path

from openpilot.common.hardware.usb import USB_DEVICES_PATH, is_chestnut_usb_id, usb_host_connected

PORT_MODE = Path("/sys/devices/platform/soc/a600000.ssusb/mode")
MODEL_PATH = Path("/sys/firmware/devicetree/base/model")

USBDEVFS_CONTROL = 0xC0185500
LTSSM_ADDRESS, LTSSM_L0 = 0xB450, 0x78


class _Control(ctypes.Structure):
  _fields_ = [("request_type", ctypes.c_uint8), ("request", ctypes.c_uint8), ("value", ctypes.c_uint16), ("index", ctypes.c_uint16),
              ("length", ctypes.c_uint16), ("timeout", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def _device() -> Path | None:
  for d in USB_DEVICES_PATH.glob("*"):
    try:
      if is_chestnut_usb_id(int((d / "idVendor").read_text(), 16), int((d / "idProduct").read_text(), 16)):
        return d
    except (OSError, ValueError):
      pass
  return None


def pcie_state() -> int | None:
  """Asks the bridge to power PCIe on, as tinygrad does on every open, and reads the link state. None: could not ask."""
  device = _device()
  if device is None:
    return None
  try:
    fd = os.open(f"/dev/bus/usb/{int((device / 'busnum').read_text()):03d}/{int((device / 'devnum').read_text()):03d}", os.O_RDWR)
  except (OSError, ValueError):
    return None
  try:
    fcntl.ioctl(fd, USBDEVFS_CONTROL, _Control(0x40, 0xF3, 1, 0, 0, 2000, None))
    state = (ctypes.c_ubyte * 1)()
    fcntl.ioctl(fd, USBDEVFS_CONTROL, _Control(0xC0, 0xE4, LTSSM_ADDRESS, 0, 1, 1000, ctypes.cast(state, ctypes.c_void_p)))
    return int(state[0])
  except OSError:
    return None
  finally:
    os.close(fd)


def wait_for_pcie(timeout: float, stop=lambda: False) -> bool:
  """Only a link state that was read as L0 counts: right after power on the bridge does not answer yet."""
  end = time.monotonic() + timeout
  while pcie_state() != LTSSM_L0:
    if stop() or time.monotonic() >= end:
      return False
    time.sleep(1.0)
  return True


def patch_fetch_fw() -> None:
  """Lets tinygrad read the GPU firmware the OS ships (/lib/firmware/amdgpu/*.zst) when a file does not say how large it unpacks.
  tinygrad's own call raises on such a file and never falls back to the download, so the eGPU does not open at all.

  From sunnypilot and zoompilot: modeld_v2/helpers.py patch_fetch_fw(), and their tinygrad's helpers.py. Here instead of in
  tinygrad_repo, as a change there makes every compiled model stale (store.tinygrad_id)."""
  try:
    import zstandard
  except ImportError:
    return
  zstandard.decompress = lambda data, *_: zstandard.ZstdDecompressor().stream_reader(data).read()  # ty: ignore[invalid-assignment]


def port_is_shared() -> bool:
  """comma three only: its USB-C port idles until something makes it a host, see dragonpilot/launch/30_chestnut.sh."""
  try:
    return b"tici" in MODEL_PATH.read_bytes() and PORT_MODE.exists()
  except OSError:
    return False


def use_port_as_host() -> bool:
  """Makes the comma three's port a host, so an eGPU connected or powered after boot is found. Not while a PC is on it."""
  if not port_is_shared():
    return False
  try:
    if PORT_MODE.read_text().strip() == "host" or usb_host_connected():
      return False
  except OSError:
    return False
  return subprocess.run(["sudo", "-n", "tee", str(PORT_MODE)], input=b"host", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode == 0
