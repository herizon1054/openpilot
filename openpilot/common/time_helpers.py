import datetime
from pathlib import Path

MIN_DATE = datetime.datetime(year=2025, month=2, day=21)
MAX_DATE = datetime.datetime(year=2035, month=1, day=1)

def min_date():
  # on systemd systems, the default time is the systemd build time
  systemd_path = Path("/lib/systemd/systemd")
  if systemd_path.exists():
    d = datetime.datetime.fromtimestamp(systemd_path.stat().st_mtime)
    return max(MIN_DATE, d + datetime.timedelta(days=1))
  return MIN_DATE

# dp - the comma three clones often boot with a plausible but wrong time (no RTC battery), which system_time_valid() can't tell
TIME_SOURCE_FILE = Path("/dev/shm/dp_time_source")  # written by timed, gone after a reboot
NTP_SYNCED_FILE = Path("/run/systemd/timesync/synchronized")

def time_source() -> str:
  """What confirmed the system time since boot: "gps", "net", "phone", "ntp", or "" when nothing did yet."""
  try:
    return TIME_SOURCE_FILE.read_text()
  except OSError:
    return "ntp" if NTP_SYNCED_FILE.exists() else ""

def system_time_valid():
  return min_date() < datetime.datetime.now() < MAX_DATE
