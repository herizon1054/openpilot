#!/usr/bin/env python3
# simple pandad wrapper that updates the panda first
import os
import glob
import usb1
import time
import signal
import subprocess

from panda_tici import Panda, PandaDFU, PandaProtocolMismatch, FW_PATH
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.hardware import COMMA_HARDWARE, HARDWARE
from openpilot.common.swaglog import cloudlog


def get_expected_signature(panda: Panda) -> bytes:
  try:
    fn = os.path.join(FW_PATH, panda.get_mcu_type().config.app_fn)
    return Panda.get_signature_from_firmware(fn)
  except Exception:
    cloudlog.exception("Error computing expected signature")
    return b""

def flash_panda(panda_serial: str) -> Panda:
  try:
    panda = Panda(panda_serial)
  except PandaProtocolMismatch:
    cloudlog.warning("detected protocol mismatch, reflashing panda")
    HARDWARE.recover_internal_panda()
    raise

  fw_signature = get_expected_signature(panda)
  internal_panda = panda.is_internal()

  panda_version = "bootstub" if panda.bootstub else panda.get_version()
  panda_signature = b"" if panda.bootstub else panda.get_signature()
  cloudlog.warning(f"Panda {panda_serial} connected, version: {panda_version}, signature {panda_signature.hex()[:16]}, expected {fw_signature.hex()[:16]}")

  if panda.bootstub or panda_signature != fw_signature:
    cloudlog.info("Panda firmware out of date, update required")
    panda.flash()
    cloudlog.info("Done flashing")

  if panda.bootstub:
    bootstub_version = panda.get_version()
    cloudlog.info(f"Flashed firmware not booting, flashing development bootloader. {bootstub_version=}, {internal_panda=}")
    if internal_panda:
      HARDWARE.recover_internal_panda()
    panda.recover(reset=(not internal_panda))
    cloudlog.info("Done flashing bootstub")

  if panda.bootstub:
    cloudlog.info("Panda still not booting, exiting")
    raise AssertionError

  panda_signature = panda.get_signature()
  if panda_signature != fw_signature:
    cloudlog.info("Version mismatch after flashing, exiting")
    raise AssertionError

  return panda


# dp - AGNOS 20.4+ removed udev, and with it 98-panda.rules (MODE 0666 for the panda's USB IDs).
# A new USB node is now root-only (0600) until AGNOS's uevent-helper.service chmods it, and that
# service only starts After=multi-user.target - but comma.service (openpilot) starts right after
# boot.service, much earlier. In that window the comma user can't open the DOS (F4) panda, so
# Panda.list() returns [] and the reset loop below starts. dplcc runs AGNOS 18.4, where udev
# still applied the rule instantly. Fix up only the panda's own nodes, the same IDs the old rule
# covered, and only when they aren't already accessible (the usual case costs no sudo call).
PANDA_USB_IDS = {
  ("bbaa", "ddcc"), ("bbaa", "ddee"),  # panda app / bootstub
  ("3801", "ddcc"), ("3801", "ddee"),  # comma's registered VID (panda_tici Panda.USB_VIDS)
  ("0483", "df11"),                    # STM32 DFU (recover)
}
USB_SYSFS_GLOB = "/sys/bus/usb/devices/*"
USB_DEV_ROOT = "/dev/bus/usb"


def _read_sysfs(path: str) -> str:
  with open(path) as f:
    return f.read().strip()


def inaccessible_panda_usb_nodes(sysfs_glob: str = USB_SYSFS_GLOB, dev_root: str = USB_DEV_ROOT) -> list[str]:
  nodes = []
  for d in sorted(glob.glob(sysfs_glob)):
    try:
      ids = (_read_sysfs(f"{d}/idVendor").lower(), _read_sysfs(f"{d}/idProduct").lower())
      if ids not in PANDA_USB_IDS:
        continue
      node = os.path.join(dev_root, f"{int(_read_sysfs(f'{d}/busnum')):03d}", f"{int(_read_sysfs(f'{d}/devnum')):03d}")
    except (OSError, ValueError):
      continue
    if os.path.exists(node) and not os.access(node, os.R_OK | os.W_OK):
      nodes.append(node)
  return nodes


def fix_panda_usb_permissions() -> None:
  if not COMMA_HARDWARE:
    return
  nodes = inaccessible_panda_usb_nodes()
  if not nodes:
    return
  cloudlog.warning(f"panda USB node(s) not accessible, fixing permissions: {nodes}")
  try:
    ret = subprocess.run(["sudo", "chmod", "666", *nodes], check=False, timeout=5)
    if ret.returncode != 0:
      # don't fail silently: a broken sudo looks exactly like "no panda" in the UI
      cloudlog.error(f"pandad.fix_usb_permissions_failed rc={ret.returncode} nodes={nodes}")
  except Exception:
    cloudlog.exception("pandad.fix_usb_permissions_failed")


# dp - ported from dplcc (fb2bb9f, 2026-08-07); dp1.0 was based on dev-alpha's pandad.py and
# never got it. After a GPIO reset the DOS (F4) panda needs a few seconds to re-enumerate on
# USB. The old fixed 3 s sleep re-reset it before it came back on slower units, so the loop
# never found a panda (UI: no panda). The H7 path got the same kind of fix in
# openpilot/selfdrive/pandad/pandad.py (PANDA_BOOT_TIMEOUT).
def wait_for_internal_panda_boot(timeout: float = 8.0, poll_interval: float = 0.5) -> bool:
  """
  After a GPIO reset, the internal panda takes a few seconds to boot its app.
  Poll until it comes back in normal mode (not bootstub) instead of immediately
  querying it and mistaking the reset boot window for a genuine firmware problem.
  Returns True if the panda came back in normal (non-bootstub) mode.
  """
  attempts = max(1, int(timeout / poll_interval))
  for _ in range(attempts):
    fix_panda_usb_permissions()
    panda_serials = Panda.list()
    if len(panda_serials) >= 1:
      try:
        with Panda(panda_serials[0]) as p:
          if not p.bootstub:
            return True
      except Exception:
        pass
    time.sleep(poll_interval)
  return False


def main() -> None:
  # signal pandad to close the relay and exit
  def signal_handler(signum, frame):
    cloudlog.info(f"Caught signal {signum}, exiting")
    nonlocal do_exit
    do_exit = True
    if process is not None:
      process.send_signal(signal.SIGINT)

  process = None
  do_exit = False
  signal.signal(signal.SIGINT, signal_handler)

  count = 0
  first_run = True
  params = Params()
  no_internal_panda_count = 0

  while not do_exit:
    try:
      count += 1
      cloudlog.event("pandad.flash_and_connect", count=count)

      # Handle missing internal panda
      if no_internal_panda_count > 0:
        if no_internal_panda_count >= 3:
          cloudlog.info("No pandas found, putting internal panda into DFU")
          HARDWARE.recover_internal_panda()
          # the DFU device re-enumerates as a new root-only node (0483:df11) too;
          # poll with the permission fix instead of a fixed sleep, or PandaDFU
          # below can't open it and the recover never happens
          for _ in range(16):
            fix_panda_usb_permissions()
            if len(PandaDFU.list()) > 0:
              break
            time.sleep(0.5)
        else:
          cloudlog.info("No pandas found, resetting internal panda")
          HARDWARE.reset_internal_panda()
          # Wait for the panda to boot back into its normal (non-bootstub) app
          # before deciding whether it actually needs to be reflashed. Without
          # this, we'd catch it mid-boot every time and flash unnecessarily.
          wait_for_internal_panda_boot()

      # dp - see fix_panda_usb_permissions(): AGNOS 20.8 has no udev panda rule
      fix_panda_usb_permissions()

      # Flash all Pandas in DFU mode
      dfu_serials = PandaDFU.list()
      if len(dfu_serials) > 0:
        for serial in dfu_serials:
          cloudlog.info(f"Panda in DFU mode found, flashing recovery {serial}")
          PandaDFU(serial).recover()
        # recovered panda re-enumerates as a new root-only node; wait with the fix
        wait_for_internal_panda_boot()

      panda_serials = Panda.list()
      if len(panda_serials) == 0:
        no_internal_panda_count += 1
        continue

      cloudlog.info(f"{len(panda_serials)} panda(s) found, connecting - {panda_serials}")

      # Flash pandas
      pandas: list[Panda] = []
      for serial in panda_serials:
        pandas.append(flash_panda(serial))

      # Ensure internal panda is present if expected
      # dp - has_internal_panda() is gone in 0.11.2: every device comma still ships has
      # one, so the check was always True and they dropped it. COMMA_HARDWARE is the same
      # distinction 0.11.1 drew - True on a comma device, False on PC.
      internal_pandas = [panda for panda in pandas if panda.is_internal()]
      if COMMA_HARDWARE and len(internal_pandas) == 0:
        cloudlog.error("Internal panda is missing, trying again")
        no_internal_panda_count += 1
        continue
      no_internal_panda_count = 0

      # sort pandas to have deterministic order
      # * the internal one is always first
      # * then sort by hardware type
      # * as a last resort, sort by serial number
      pandas.sort(key=lambda x: (not x.is_internal(), x.get_type(), x.get_usb_serial()))
      panda_serials = [p.get_usb_serial() for p in pandas]

      for panda in pandas:
        # check health for lost heartbeat
        health = panda.health()
        if health["heartbeat_lost"]:
          params.put_bool("PandaHeartbeatLost", True)
          cloudlog.event("heartbeat lost", deviceState=health, serial=panda.get_usb_serial())
        if health["som_reset_triggered"]:
          cloudlog.event("panda.som_reset_triggered", health=health, serial=panda.get_usb_serial())

      if first_run:
        # reset panda to ensure we're in a good state. NOT reconnect=True: the
        # library's reconnect loop can't chmod, and on AGNOS 20.8 the panda
        # re-enumerates as a new root-only USB node, so reconnect would fail
        # for 15 s, throw, and this loop would reset it again forever
        # (UI: no panda, even though the panda was found and flashed fine).
        # Reset without reconnecting, then wait with the permission fix; the
        # C++ pandad below is what actually needs to open it.
        for panda in pandas:
          cloudlog.info(f"Resetting panda {panda.get_usb_serial()}")
          panda.reset(reconnect=False)
        if not wait_for_internal_panda_boot():
          cloudlog.error("Panda did not come back after first-run reset, trying again")
          continue

      for p in pandas:
        p.close()
    # TODO: wrap all panda exceptions in a base panda exception
    except (usb1.USBErrorNoDevice, usb1.USBErrorPipe):
      # a panda was disconnected while setting everything up. let's try again
      cloudlog.exception("Panda USB exception while setting up")
      continue
    except PandaProtocolMismatch:
      cloudlog.exception("pandad.protocol_mismatch")
      continue
    except Exception:
      cloudlog.exception("pandad.uncaught_exception")
      continue

    first_run = False

    # last chance before the C++ pandad opens the node as the comma user
    fix_panda_usb_permissions()

    # run pandad with all connected serials as arguments
    os.environ['MANAGER_DAEMON'] = 'pandad'
    process = subprocess.Popen(["./pandad", *panda_serials], cwd=os.path.join(BASEDIR, "dragonpilot/selfdrive/pandad_tici"))
    process.wait()


if __name__ == "__main__":
  main()
