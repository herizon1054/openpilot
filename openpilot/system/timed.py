#!/usr/bin/env python3
import datetime
import http.client
import subprocess
import threading
import time
from email.utils import parsedate_to_datetime
from typing import NoReturn

import openpilot.cereal.messaging as messaging
from openpilot.common.time_helpers import TIME_SOURCE_FILE, min_date, MAX_DATE, system_time_valid, time_source
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.gps import get_gps_location_service
from openpilot.system.ubloxd import phone_assist


# dp - plain HTTP on purpose: with a wrong clock, HTTPS certificates look expired
# some are blocked in China, or answer slowly elsewhere: any two that agree will do
TIME_HOSTS = ("www.msftconnecttest.com", "cp.cloudflare.com", "www.google.com", "www.baidu.com", "connectivitycheck.gstatic.com")
NET_AGREE_S = 3.
NET_RETRY_S = 15.
CLOCK_ERROR_S = 30.


def set_time(new_time):
  diff = datetime.datetime.now(datetime.UTC).replace(tzinfo=None) - new_time
  if abs(diff) < datetime.timedelta(seconds=10):
    cloudlog.debug(f"Time diff too small: {diff}")
    return

  cloudlog.debug(f"Setting time to {new_time}")
  try:
    subprocess.run(f"TZ=UTC date -s '{new_time}'", shell=True, check=True)
  except subprocess.CalledProcessError:
    cloudlog.exception("timed.failed_setting_time")


def server_time(host: str) -> tuple[datetime.datetime, float]:
  """(the Date header of a web server (UTC, naive), time.monotonic() when it was made)"""
  conn = http.client.HTTPConnection(host, timeout=4)
  try:
    conn.request("HEAD", "/")
    r = conn.getresponse()
    now = time.monotonic()
    t = parsedate_to_datetime(r.getheader("Date") or "").astimezone(datetime.UTC).replace(tzinfo=None)
    # answered from a cache: Date is when it was stored, Age how long ago that was
    return t, now - float(r.getheader("Age") or 0)
  finally:
    conn.close()


def get_net_time(hosts=TIME_HOSTS) -> datetime.datetime | None:
  """The time according to two web servers that agree (UTC, naive), for networks where NTP is blocked or slow.
  One isn't enough: caches can answer with an old Date (captive.apple.com was 24.5 hours behind)."""
  boots: list[datetime.datetime] = []   # when time.monotonic() was 0, according to each server
  for host in hosts:
    try:
      t, at = server_time(host)
      if min_date() < t < MAX_DATE:
        boot = t - datetime.timedelta(seconds=at)
        if any(abs((boot - b).total_seconds()) < NET_AGREE_S for b in boots):
          return boot + datetime.timedelta(seconds=time.monotonic())
        boots.append(boot)
    except (OSError, ValueError, OverflowError, http.client.HTTPException):
      pass
  return None


def net_time_thread() -> None:
  while not time_source():
    if (t := get_net_time()) is not None and not time_source():
      set_time(t)
      confirm_time("net")
      return
    time.sleep(NET_RETRY_S)


def use_phone_time() -> None:
  """No internet: opview may have sent the phone's time (phone_assist.py)."""
  if not time_source() and (t := phone_assist.phone_time()) is not None:
    set_time(t)
    confirm_time("phone")


def confirm_time(source: str) -> None:
  try:
    TIME_SOURCE_FILE.write_text(source)
  except OSError:
    cloudlog.exception("can't write the time source")


class ClockCheck:
  """Remembers whether this device boots with a wrong time: the correction made when the time gets confirmed.
  pigeond then doesn't give the GPS an unconfirmed time, it would search for the wrong satellites."""
  def __init__(self, params: Params):
    self.params = params
    self.offset = time.time() - time.monotonic()
    self.done = bool(time_source())   # already confirmed: the correction is unknown

  def update(self) -> None:
    if self.done or not time_source():
      return
    self.done = True
    bad = abs(time.time() - time.monotonic() - self.offset) > CLOCK_ERROR_S
    if bad != self.params.get_bool("ClockUnreliable"):
      self.params.put_bool("ClockUnreliable", bad)
    cloudlog.warning(f"time confirmed by {time_source()}, clock at boot was {'wrong' if bad else 'fine'}")


def main() -> NoReturn:
  """
    timed has two responsibilities:
    - getting the current time from GPS
    - publishing the time in the logs

    AGNOS will also use NTP to update the time. dp - if that takes long, the time of two web servers is used.
  """

  params = Params()
  gps_location_service = get_gps_location_service(params)

  pm = messaging.PubMaster(['clocks'])
  sm = messaging.SubMaster([gps_location_service])
  clock_check = ClockCheck(params)
  threading.Thread(target=net_time_thread, daemon=True).start()
  while True:
    sm.update(1000)
    use_phone_time()
    clock_check.update()

    msg = messaging.new_message('clocks')
    msg.valid = system_time_valid()
    msg.clocks.wallTimeNanos = time.time_ns()
    pm.send('clocks', msg)

    gps = sm[gps_location_service]
    gps_time = datetime.datetime.fromtimestamp(gps.unixTimestampMillis / 1000., datetime.UTC).replace(tzinfo=None)
    if not sm.updated[gps_location_service] or (time.monotonic() - sm.logMonoTime[gps_location_service] / 1e9) > 2.0:
      continue
    if not gps.hasFix:
      continue
    if gps_time < min_date() or gps_time > MAX_DATE:
      continue

    set_time(gps_time)
    if time_source() != "gps":
      confirm_time("gps")
    clock_check.update()
    time.sleep(10)

if __name__ == "__main__":
  main()
