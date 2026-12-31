import datetime
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from openpilot.common import time_helpers
from openpilot.system import timed


class TestTimedClock(unittest.TestCase):
  def setUp(self):
    d = TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.ntp = Path(d.name) / "synchronized"
    for m in (time_helpers, timed):
      p = mock.patch.object(m, "TIME_SOURCE_FILE", Path(d.name) / "source")
      p.start()
      self.addCleanup(p.stop)
    p = mock.patch.object(time_helpers, "NTP_SYNCED_FILE", self.ntp)
    p.start()
    self.addCleanup(p.stop)

  def test_time_source(self):
    assert timed.time_source() == ""
    self.ntp.touch()
    assert timed.time_source() == "ntp"
    timed.confirm_time("gps")
    assert timed.time_source() == "gps"

  def test_clock_check(self):
    for was, error, expected in ((False, 3600., True), (True, 1., False), (False, 1., None)):
      with self.subTest(was=was, error=error):
        self.ntp.unlink(missing_ok=True)
        params = mock.Mock()
        params.get_bool.return_value = was
        c = timed.ClockCheck(params)
        c.update()
        params.put_bool.assert_not_called()   # not confirmed yet
        c.offset -= error
        self.ntp.touch()
        c.update()
        c.update()
        assert [x.args for x in params.put_bool.call_args_list] == ([] if expected is None else [("ClockUnreliable", expected)])
    c = timed.ClockCheck(params)   # confirmed before timed started: unknown
    assert c.done

  def _server(self, date, age=None):
    class H(BaseHTTPRequestHandler):
      def do_HEAD(self):
        self.send_response_only(301)
        if date is not None:
          self.send_header("Date", date)
        if age is not None:
          self.send_header("Age", age)
        self.end_headers()
      def log_message(self, *a):
        pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    self.addCleanup(s.server_close)
    self.addCleanup(s.shutdown)
    return f"127.0.0.1:{s.server_port}"

  def test_net_time(self):
    good, good2, old, bad, none = (self._server(d) for d in (
      "Tue, 29 Dec 2026 16:02:49 GMT", "Tue, 29 Dec 2026 16:02:50 GMT", "Thu, 01 Jan 1970 00:00:00 GMT", "x", None))
    stale = self._server("Mon, 28 Dec 2026 15:35:23 GMT")            # captive.apple.com, 2026-12-30
    cached = self._server("Mon, 28 Dec 2026 16:02:49 GMT", 86400)    # says how old it is
    with mock.patch.object(timed, "min_date", lambda: time_helpers.MIN_DATE):
      for hosts in (("127.0.0.1:9", none, old, bad, stale, good, good2), (good, stale, good2), (stale, good2, cached)):
        t = timed.get_net_time(hosts)
        assert abs((t - datetime.datetime(2026, 12, 29, 16, 2, 49)).total_seconds()) < 2.5, (hosts, t)
      for hosts in ((good,), (stale,), (stale, good), (old, old, bad, bad), (none, none)):   # nothing confirms it
        assert timed.get_net_time(hosts) is None

  def test_net_time_thread(self):
    t = datetime.datetime(2026, 12, 29)
    with mock.patch.object(timed, "get_net_time", side_effect=[None, t]), mock.patch.object(timed, "set_time") as st, \
         mock.patch.object(timed.time, "sleep"):
      timed.net_time_thread()
      st.assert_called_once_with(t)
      assert timed.time_source() == "net"
      timed.net_time_thread()   # nothing left to do
      st.assert_called_once()


if __name__ == "__main__":
  unittest.main()
