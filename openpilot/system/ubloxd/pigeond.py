#!/usr/bin/env python3
import sys
import time
import signal
import struct
import threading
from datetime import datetime, UTC

from openpilot.cereal import log, messaging
from openpilot.common.time_helpers import system_time_valid, time_source
from openpilot.common.params import Params
from openpilot.common.serial import Serial
from openpilot.common.swaglog import cloudlog
from openpilot.common.hardware import COMMA_HARDWARE, HARDWARE
from openpilot.common.gpio import gpio_init, gpio_set
from openpilot.common.hardware.comma.pins import GPIO
from openpilot.system.ubloxd import agps, phone_assist

UBLOX_TTY = "/dev/ttyHS0"

UBLOX_HEADER = b"\xb5\x62"
UBLOX_ACK = b"\xb5\x62\x05\x01\x02\x00"
UBLOX_NACK = b"\xb5\x62\x05\x00\x02\x00"
UBLOX_SOS_ACK = b"\xb5\x62\x09\x14\x08\x00\x02\x00\x00\x00\x01\x00\x00\x00"
UBLOX_SOS_NACK = b"\xb5\x62\x09\x14\x08\x00\x02\x00\x00\x00\x00\x00\x00\x00"
UBLOX_BACKUP_RESTORE_MSG = b"\xb5\x62\x09\x14\x08\x00\x03"
UBLOX_ASSIST_ACK = b"\xb5\x62\x13\x60\x08\x00"

ASSIST_RETRY_S = 60.  # dp - after a failed AssistNow download

CFG_GNSS = b"\xB5\x62\x06\x3E"
GNSS_ID_GALILEO = 2
galileo_failed = False


def needs_reinit(dat: bytes) -> bool:
  """The ublox lost its config (wrong baudrate). dp - only if there is no UBX message in there either: after the tty buffer
  overflowed, the data can start anywhere in a message, and power cycling the GPS for that restarts the satellite search."""
  return dat[0] == 0x00 and UBLOX_HEADER not in dat


def set_power(enabled: bool) -> None:
  gpio_init(GPIO.UBLOX_SAFEBOOT_N, True)
  gpio_init(GPIO.GNSS_PWR_EN, True)
  gpio_init(GPIO.UBLOX_RST_N, True)

  gpio_set(GPIO.UBLOX_SAFEBOOT_N, True)
  gpio_set(GPIO.GNSS_PWR_EN, enabled)
  gpio_set(GPIO.UBLOX_RST_N, enabled)

def add_ubx_checksum(msg: bytes) -> bytes:
  A = B = 0
  for b in msg[2:]:
    A = (A + b) % 256
    B = (B + A) % 256
  return msg + bytes([A, B])


class TTYPigeon:
  def __init__(self):
    self.tty = Serial(UBLOX_TTY, baudrate=9600, timeout=0)

  def send(self, dat: bytes) -> None:
    self.tty.write(dat)

  def receive(self) -> bytes:
    dat = b''
    while len(dat) < 0x1000:
      d = self.tty.read(0x40)
      dat += d
      if len(d) == 0:
        break
    return dat

  def set_baud(self, baud: int) -> None:
    self.tty.baudrate = baud

  def wait_for_ack(self, ack: bytes = UBLOX_ACK, nack: bytes = UBLOX_NACK, timeout: float = 0.5) -> bool:
    dat = b''
    st = time.monotonic()
    while True:
      dat += self.receive()
      if ack in dat:
        return True
      elif nack in dat:
        cloudlog.error("Received NACK from ublox")
        return False
      elif time.monotonic() - st > timeout:
        cloudlog.error("No response from ublox")
        raise TimeoutError('No response from ublox')
      time.sleep(0.001)

  def send_with_ack(self, dat: bytes, ack: bytes = UBLOX_ACK, nack: bytes = UBLOX_NACK) -> None:
    self.send(dat)
    self.wait_for_ack(ack, nack)

  def wait_for_backup_restore_status(self, timeout: float = 1.) -> int:
    dat = b''
    st = time.monotonic()
    while True:
      dat += self.receive()
      position = dat.find(UBLOX_BACKUP_RESTORE_MSG)
      if position >= 0 and len(dat) >= position + 11:
        return dat[position + 10]
      elif time.monotonic() - st > timeout:
        cloudlog.error("No backup restore response from ublox")
        raise TimeoutError('No response from ublox')
      time.sleep(0.001)

def time_usable() -> bool:
  """dp - a wrong time is worse than none: the GPS looks for satellites that aren't there."""
  return system_time_valid() and (bool(time_source()) or not Params().get_bool("ClockUnreliable"))


class ClockWatch:
  """dp - follows the system time after init(): it may get confirmed or corrected (NTP, web or phone) only later."""
  def __init__(self):
    self.sent: float | None = None   # wall clock - monotonic when the GPS was given the time
    self._next = 0.

  @staticmethod
  def offset() -> float:
    return time.time() - time.monotonic()

  def action(self) -> str:
    """"send": there is a good time now, and the GPS has none. "restart": the GPS was given a wrong one."""
    if time.monotonic() < self._next:
      return ""
    self._next = time.monotonic() + 1.
    if time_source() not in ("ntp", "net", "phone"):   # "gps": it has a fix, leave it alone
      return ""
    if self.sent is None:
      return "send" if time_usable() else ""
    return "restart" if abs(self.offset() - self.sent) > 30. else ""


clock_watch = ClockWatch()


def send_time(pigeon: TTYPigeon) -> None:
  if not time_usable():
    return
  clock_watch.sent = clock_watch.offset()

  cloudlog.warning("Sending current time to ublox")

  # UBX-MGA-INI-TIME_UTC
  t_now = datetime.now(UTC).replace(tzinfo=None)
  msg = add_ubx_checksum(b"\xB5\x62\x13\x40\x18\x00" + struct.pack("<BBBBHBBBBBxIHxxI",
    0x10,
    0x00,
    0x00,
    0x80,
    t_now.year,
    t_now.month,
    t_now.day,
    t_now.hour,
    t_now.minute,
    t_now.second,
    t_now.microsecond * 1000,
    30,
    0
  ))
  pigeon.send_with_ack(msg, ack=UBLOX_ASSIST_ACK)

def save_almanac(pigeon: TTYPigeon) -> None:
  # store almanac in flash
  pigeon.send(b"\xB5\x62\x09\x14\x04\x00\x00\x00\x00\x00\x21\xEC")
  try:
    if pigeon.wait_for_ack(ack=UBLOX_SOS_ACK, nack=UBLOX_SOS_NACK):
      cloudlog.info("Done storing almanac")
    else:
      cloudlog.error("Error storing almanac")
  except TimeoutError:
    pass

def init_baudrate(pigeon: TTYPigeon):
  # ublox default setting on startup is 9600 baudrate
  pigeon.set_baud(9600)

  # $PUBX,41,1,0007,0003,460800,0*15\r\n
  pigeon.send(b"\x24\x50\x55\x42\x58\x2C\x34\x31\x2C\x31\x2C\x30\x30\x30\x37\x2C\x30\x30\x30\x33\x2C\x34\x36\x30\x38\x30\x30\x2C\x30\x2A\x31\x35\x0D\x0A")
  time.sleep(0.1)
  pigeon.set_baud(460800)


def send_position(pigeon: TTYPigeon) -> None:
  if not (position := Params().get("LastGPSPosition")):
    return

  with log.Event.from_bytes(position) as evt:
    gps = evt.gpsLocationExternal
    if datetime.now(UTC).timestamp() - gps.unixTimestampMillis / 1000 > 7 * 24 * 3600:
      return
    cloudlog.warning("Sending last position to ublox")

    # UBX-MGA-INI-POS_LLH
    msg = add_ubx_checksum(b"\xB5\x62\x13\x40\x14\x00" + struct.pack("<BB2xiiiI",
      0x01, 0x00,
      round(gps.latitude * 1e7),
      round(gps.longitude * 1e7),
      round(gps.altitude * 100),
      100_000 * 100,
    ))
  pigeon.send_with_ack(msg, ack=UBLOX_ASSIST_ACK)


def galileo_enabled(pigeon: TTYPigeon, timeout: float = 0.5) -> bool | None:
  """dp - from UBX-CFG-GNSS. None: no answer, or a chip that doesn't list Galileo"""
  pigeon.send(add_ubx_checksum(CFG_GNSS + b"\x00\x00"))
  dat = b''
  st = time.monotonic()
  while time.monotonic() - st < timeout:
    dat += pigeon.receive()
    i = dat.find(CFG_GNSS)
    if i >= 0 and len(dat) >= i + 6 and len(dat) >= (end := i + 6 + struct.unpack_from("<H", dat, i + 4)[0]) + 2:
      # header of 4 bytes, then per GNSS: id, reserved channels, max channels, -, flags (u32, bit 0 = enabled)
      return next((bool(dat[b + 4] & 1) for b in range(i + 10, end - 7, 8) if dat[b] == GNSS_ID_GALILEO), None)
    time.sleep(0.001)
  return None


def enable_galileo(pigeon: TTYPigeon) -> None:
  """dp - comma three: more satellites. Off by default in the u-blox M8, openpilot doesn't set it.
  Per u-blox (UBX-21004937): wait 0.5 s after the ACK, then a hardware reset. That drops what isn't saved, so save it in the
  battery backed RAM first (not the ports: init_baudrate sets those). Whatever goes wrong, GPS + GLONASS go on as before."""
  global galileo_failed
  if galileo_failed or HARDWARE.get_device_type() != "tici":
    return
  galileo_failed = True   # until it works: don't lose time with it in every re-init
  try:
    if (enabled := galileo_enabled(pigeon)) is not False:
      galileo_failed = not enabled
      cloudlog.warning("Galileo is on" if enabled else "Galileo not supported")
      return
    # one block: Galileo, 4 channels reserved, 8 at most (the chip's defaults), signal E1, enable
    pigeon.send(add_ubx_checksum(CFG_GNSS + struct.pack("<HBBBBBBBBI", 12, 0, 0, 0xFF, 1, GNSS_ID_GALILEO, 4, 8, 0, 0x01010001)))
    if not pigeon.wait_for_ack():
      return
    time.sleep(0.5)
    # UBX-CFG-CFG: save everything but the ports and messages, in the battery backed RAM only
    pigeon.send_with_ack(add_ubx_checksum(b"\xB5\x62\x06\x09" + struct.pack("<HIIIB", 13, 0, 0x1F18, 0, 0x01)))
    # UBX-CFG-RST: keep all the data (hot start), hardware reset. Has no ACK
    pigeon.send(add_ubx_checksum(b"\xB5\x62\x06\x04\x04\x00\x00\x00\x00\x00"))
    time.sleep(1.0)
    init_baudrate(pigeon)
    galileo_failed = not galileo_enabled(pigeon)
    cloudlog.warning("Galileo is still off after the reset" if galileo_failed else "Galileo turned on")
  except Exception:
    cloudlog.exception("failed to turn on Galileo")
    init_baudrate(pigeon)


def init_pigeon(pigeon: TTYPigeon) -> bool:
  # try initializing a few times
  for _ in range(10):
    try:

      # setup port config
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x14\x00\x03\xFF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x01\x00\x00\x00\x00\x00\x1E\x7F")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x14\x00\x00\xFF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x19\x35")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x14\x00\x01\x00\x00\x00\xC0\x08\x00\x00\x00\x08\x07\x00\x01\x00\x01\x00\x00\x00\x00\x00\xF4\x80")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x14\x00\x04\xFF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x1D\x85")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x00\x00\x06\x18")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x01\x00\x01\x08\x22")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x01\x00\x03\x0A\x24")

      # UBX-CFG-RATE (0x06 0x08)
      pigeon.send_with_ack(b"\xB5\x62\x06\x08\x06\x00\x64\x00\x01\x00\x00\x00\x79\x10")

      # UBX-CFG-NAV5 (0x06 0x24)
      pigeon.send_with_ack(b"\xB5\x62\x06\x24\x24\x00\x07\x00\x04\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x5C\xAB")

      # UBX-CFG-ODO (0x06 0x1E)
      pigeon.send_with_ack(b"\xB5\x62\x06\x1E\x14\x00\x00\x00\x00\x00\x01\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x3C\x37")
      pigeon.send_with_ack(b"\xB5\x62\x06\x39\x08\x00\xFF\xAD\x62\xAD\x1E\x63\x00\x00\x83\x0C")
      pigeon.send_with_ack(b"\xB5\x62\x06\x23\x28\x00\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x56\x24")

      # UBX-CFG-NAV5 (0x06 0x24)
      pigeon.send_with_ack(b"\xB5\x62\x06\x24\x00\x00\x2A\x84")
      pigeon.send_with_ack(b"\xB5\x62\x06\x23\x00\x00\x29\x81")
      pigeon.send_with_ack(b"\xB5\x62\x06\x1E\x00\x00\x24\x72")
      pigeon.send_with_ack(b"\xB5\x62\x06\x39\x00\x00\x3F\xC3")

      # UBX-CFG-MSG (set message rate)
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x01\x07\x01\x13\x51")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x02\x15\x01\x22\x70")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x02\x13\x01\x20\x6C")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x0A\x09\x01\x1E\x70")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x0A\x0B\x01\x20\x74")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x01\x35\x01\x41\xAD")
      cloudlog.debug("pigeon configured")

      # try restoring almanac backup
      pigeon.send(b"\xB5\x62\x09\x14\x00\x00\x1D\x60")
      restore_status = pigeon.wait_for_backup_restore_status()
      if restore_status == 2:
        cloudlog.warning("almanac backup restored")
      elif restore_status == 3:
        cloudlog.warning("no almanac backup found")
      else:
        cloudlog.error(f"failed to restore almanac backup, status: {restore_status}")

      cloudlog.warning("Pigeon GPS on!")
      break
    except TimeoutError:
      cloudlog.warning("Initialization failed, trying again!")
  else:
    cloudlog.warning("Failed to initialize pigeon")
    return False
  return True

def deinitialize_and_exit(pigeon: TTYPigeon | None):
  try:
    if pigeon is not None:
      # controlled GNSS stop
      pigeon.send(b"\xB5\x62\x06\x04\x04\x00\x00\x00\x08\x00\x16\x74")
      # dp - comma three, which also locates offroad: keep what was received since the last save (every 5 min) for the next start
      if HARDWARE.get_device_type() == "tici" and time_source() == "gps":
        save_almanac(pigeon)
  except Exception:
    cloudlog.exception("failed to stop ublox cleanly")
  finally:
    # turn off power and exit cleanly
    set_power(False)
  sys.exit(0)

def send_time_and_position(pigeon: TTYPigeon) -> None:
  if system_time_valid():
    try:
      send_time(pigeon)
      send_position(pigeon)
    except Exception:
      cloudlog.exception("failed to send time and position to ublox")

def init(pigeon: TTYPigeon) -> None:
  # register exit handler
  signal.signal(signal.SIGINT, lambda sig, frame: deinitialize_and_exit(pigeon))

  clock_watch.sent = None

  # power cycle ublox
  set_power(False)
  time.sleep(0.1)
  set_power(True)
  # rick - make sleep twice long, give LITE more time.
  time.sleep(1.0)

  init_baudrate(pigeon)
  enable_galileo(pigeon)
  init_pigeon(pigeon)

  send_time_and_position(pigeon)

def run_receiving(duration: int = 0):
  pm = messaging.PubMaster(['ubloxRaw'])

  pigeon = TTYPigeon()
  init(pigeon)

  start_time = time.monotonic()
  last_almanac_save = time.monotonic()
  assist_attempted = False
  assist_messages = None

  def download_assistnow() -> None:
    nonlocal assist_messages
    sm = messaging.SubMaster(['deviceState'])
    start = time.monotonic()
    next_download = 0.
    while not assist_messages:
      sm.update(1000)
      time.sleep(1.)
      if not time_source() and time.monotonic() - start < 30.:
        continue  # dp - with a wrong time all of it looks expired; timed is getting the right one
      if not time_usable():
        continue
      online = sm['deviceState'].networkType != log.DeviceState.NetworkType.none
      msgs = phone_assist.ephemeris(datetime.now(UTC))   # dp - opview brought it along
      if len(msgs) >= (agps.ENOUGH_SATS if online else 1):   # when almost expired, get better ones if possible
        cloudlog.warning(f"AGPS: {len(msgs)} messages from the phone")
        assist_messages = msgs
        break
      if time.monotonic() >= next_download and online:
        try:
          assist_messages = agps.download()  # dp - in its own process, see agps.py
        except Exception:
          cloudlog.exception("failed to get AssistNow messages")
        next_download = time.monotonic() + ASSIST_RETRY_S
  threading.Thread(target=download_assistnow, daemon=True).start()

  while (duration == 0) or (time.monotonic() - start_time < duration):
    if assist_messages and not assist_attempted:
      assist_attempted = True
      try:
        send_time(pigeon)  # dp - first: the receiver needs the time to use the ephemeris
        for msg in agps.usable(assist_messages, datetime.now(UTC)):
          pigeon.send_with_ack(msg, ack=UBLOX_ASSIST_ACK)
        cloudlog.warning("AssistNow messages sent")
      except Exception:
        cloudlog.warning("failed to send AssistNow messages")

    action = clock_watch.action()
    if action == "send":
      send_time_and_position(pigeon)
    elif action == "restart":
      cloudlog.warning("system time was corrected, restarting the GPS with the right one")
      init(pigeon)
      assist_attempted = False
      continue

    dat = pigeon.receive()
    if len(dat) > 0:
      if needs_reinit(dat):
        cloudlog.warning("received invalid data from ublox, re-initing!")
        init(pigeon)
        assist_attempted = False
        continue

      # send out to socket
      msg = messaging.new_message('ubloxRaw', len(dat), valid=True)
      msg.ubloxRaw = dat[:]
      pm.send('ubloxRaw', msg)

      # save almanac every 5 minutes
      if (time.monotonic() - last_almanac_save) > 60*5:
        save_almanac(pigeon)
        last_almanac_save = time.monotonic()
    else:
      # prevent locking up a CPU core if ublox disconnects
      time.sleep(0.001)


def main():
  assert COMMA_HARDWARE, "unsupported hardware for pigeond"
  run_receiving()

if __name__ == "__main__":
  main()
