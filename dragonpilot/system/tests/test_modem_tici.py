"""dp - offline tests for the comma three modem daemon. No device needed: AT, serial and params are mocked.

Covers the four SIM scenarios, and the data path choice:
  1. no SIM          -> fast retries, then 10s backoff with CFUN re-init probe
  2. SIM, no network -> stays SEARCHING, registration published
  3. SIM, registered -> CONNECTING (roaming honored), QMI failures logged
  4. SIM swap        -> removal detected via failed ICCID reads, change via new ICCID
  5. QMI or PPP      -> QMI only on a comma three; over AT$QCRMCALL where the OS ships no qmicli
"""
import subprocess
import unittest
from unittest.mock import patch

from dragonpilot.system.hardware import modem_tici as modem


class FakePPP:
  def kill(self): pass
  def cleanup_routes(self): pass
  def reset_data_port(self): pass


class FakeModem(modem.Modem):
  """Modem with serial/AT, params and state publishing stubbed out."""

  def __init__(self):
    super().__init__()
    self._ppp = FakePPP()
    self.at_log = []
    self.sim_present = False
    self.creg = "0,0"       # <n>,<stat> for AT+CREG?/AT+CGREG?
    self.params = {}
    self.published = []

  def _at(self, cmd):
    self.at_log.append(cmd)
    if cmd == "AT+CGSN":
      return ["865167060850998"]
    if cmd == "AT+QCCID":
      return ["+QCCID: 89610149328109000041"] if self.sim_present else []
    if cmd == "AT+CIMI":
      return ["505015606889107"] if self.sim_present else []
    if cmd == "AT+GMR":
      return ["EG25GGBR07A08M2G"]
    if cmd in ("AT+CREG?", "AT+CGREG?"):
      return [f"+{cmd[3:-1]}: {self.creg}"]
    return ["OK"]

  def _init_at_channel(self):
    return True

  def _sync_ports(self):
    return True

  def _read_param(self, key):
    return self.params.get(key, "")

  def _publish_state(self, **kwargs):
    self.S.update(kwargs)
    self.published.append(dict(kwargs))


class ModemTestCase(unittest.TestCase):
  def setUp(self):
    self.now = 1000.0
    for p in (
      patch.object(modem.time, "monotonic", lambda: self.now),
      patch.object(modem.time, "sleep", lambda s: None),
      patch.object(modem.os.path, "exists", lambda p: True),
      patch.object(modem.glob, "glob", lambda p: ["/dev/ttyUSB2", "/dev/ttyUSB3"]),
      patch.dict(modem.os.environ),
    ):
      p.start()
      self.addCleanup(p.stop)
    modem.os.environ.pop("TICI_DOS", None)
    self.m = FakeModem()

  def tick_init(self, dt=1.0):
    st = self.m._do_initializing()
    self.now += dt
    return st


class TestNoSim(ModemTestCase):
  """Case 1: no SIM inserted."""

  def test_fast_retries_then_backoff_probe(self):
    for _ in range(modem.INIT_FAST_RETRIES - 1):
      self.assertEqual(self.tick_init(), modem.State.INITIALIZING)
    self.assertNotIn("AT+CFUN=0", self.m.at_log)

    # hitting the limit: publish identity (imei) + CFUN re-init + enter backoff
    self.assertEqual(self.tick_init(), modem.State.INITIALIZING)
    self.assertIn("AT+CFUN=0", self.m.at_log)
    self.assertIn("AT+CFUN=1", self.m.at_log)
    self.assertTrue(any(p.get("imei") for p in self.m.published), "IMEI must be published without a SIM")

    # inside the backoff window: no AT traffic at all
    n = len(self.m.at_log)
    for _ in range(int(modem.NO_SIM_POLL_INTERVAL) - 2):
      self.assertEqual(self.tick_init(), modem.State.INITIALIZING)
    self.assertEqual(len(self.m.at_log), n)

    # after the window: another probe incl. SIM re-init
    self.now += modem.NO_SIM_POLL_INTERVAL
    cfuns = self.m.at_log.count("AT+CFUN=0")
    self.tick_init()
    self.assertEqual(self.m.at_log.count("AT+CFUN=0"), cfuns + 1)

  def test_sim_inserted_during_backoff_recovers(self):
    for _ in range(modem.INIT_FAST_RETRIES):
      self.tick_init()
    self.m.sim_present = True
    self.now += modem.NO_SIM_POLL_INTERVAL
    self.assertEqual(self.tick_init(), modem.State.SEARCHING)
    self.assertEqual(self.m._init_fails, 0)

  def test_sim_present_no_backoff(self):
    self.m.sim_present = True
    self.assertEqual(self.tick_init(), modem.State.SEARCHING)
    self.assertNotIn("AT+CFUN=0", self.m.at_log)


class TestRegistration(ModemTestCase):
  """Cases 2 + 3: SIM present, network denies / accepts registration."""

  def setUp(self):
    super().setUp()
    self.m.sim_present = True
    self.assertEqual(self.tick_init(), modem.State.SEARCHING)

  def test_denied_stays_searching_and_publishes(self):
    self.m.creg = "2,3"  # denied
    self.assertEqual(self.m._do_searching(), modem.State.SEARCHING)
    self.assertEqual(self.m.S["registration"], "denied")

  def test_registered_home_connects(self):
    self.m.creg = "2,1"  # home
    self.assertEqual(self.m._do_searching(), modem.State.CONNECTING)

  def test_roaming_blocked_without_param(self):
    self.m.creg = "2,5"  # roaming, GsmRoaming unset
    self.assertEqual(self.m._do_searching(), modem.State.SEARCHING)
    self.assertEqual(self.m.S["registration"], "roaming")

  def test_roaming_allowed_with_param(self):
    self.m.params["GsmRoaming"] = "1"
    self.m._roaming_allowed = self.m._is_roaming_allowed()
    self.m.creg = "2,5"
    self.assertEqual(self.m._do_searching(), modem.State.CONNECTING)


class TestQMIFailureLogging(ModemTestCase):
  """Case 3 sub-case: registered but data call rejected (e.g. wrong APN)."""

  def test_start_network_failure_logged(self):
    q = modem.QMISession()
    fail = subprocess.CompletedProcess([], 1, stdout="", stderr="error: couldn't start network: cause 33 option-unsubscribed")
    ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")
    with patch.object(modem.subprocess, "run", return_value=ok), \
         patch.object(modem.QMISession, "_qmicli", return_value=fail), \
         patch.object(modem.QMISession, "_param", return_value="badapn"), \
         self.assertLogs(level="WARNING") as logs:
      q.start()
    self.assertTrue(any("QMI start-network failed" in line and "cause 33" in line for line in logs.output))


class TestSimSwap(ModemTestCase):
  """Case 4: SIM removed or exchanged while running."""

  def setUp(self):
    super().setUp()
    self.m.sim_present = True
    self.assertEqual(self.tick_init(), modem.State.SEARCHING)

  def test_removal_detected_after_consecutive_failures(self):
    self.m.sim_present = False
    for i in range(modem.ICCID_FAIL_LIMIT - 1):
      self.m._check_iccid(modem.State.SEARCHING)
      self.assertFalse(self.m._sim_change, f"tripped too early at {i + 1}")
    self.m._check_iccid(modem.State.SEARCHING)
    self.assertTrue(self.m._sim_change)

  def test_transient_read_failures_do_not_trigger(self):
    for _ in range(modem.ICCID_FAIL_LIMIT * 2):
      self.m.sim_present = False
      self.m._check_iccid(modem.State.SEARCHING)
      self.m.sim_present = True
      self.m._check_iccid(modem.State.SEARCHING)
    self.assertFalse(self.m._sim_change)

  def test_new_iccid_triggers_sim_change(self):
    orig_at = self.m._at
    def at_new_sim(cmd):
      if cmd == "AT+QCCID":
        return ["+QCCID: 89014103333720483441"]
      return orig_at(cmd)
    self.m._at = at_new_sim
    self.m._check_iccid(modem.State.SEARCHING)
    self.assertTrue(self.m._sim_change)


class TestDataPath(ModemTestCase):
  """Case 5: which session carries the data."""

  def setUp(self):
    super().setUp()
    self.m.sim_present = True

  def init_with(self, tici_dos, qmicli):
    if tici_dos:
      modem.os.environ["TICI_DOS"] = "1"
    ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")
    with patch.object(modem.shutil, "which", lambda name: "/usr/bin/qmicli" if qmicli else None), \
         patch.object(modem.subprocess, "run", return_value=ok):
      self.assertEqual(self.tick_init(), modem.State.SEARCHING)
    return isinstance(self.m._ppp, modem.QMISession)

  def test_comma_three_uses_qmi(self):
    self.assertTrue(self.init_with(tici_dos=True, qmicli=True))
    self.assertIs(type(self.m._ppp), modem.QMISession)

  def test_other_devices_stay_on_ppp(self):
    self.assertFalse(self.init_with(tici_dos=False, qmicli=True))

  def test_no_qmicli_dials_over_at(self):
    self.assertTrue(self.init_with(tici_dos=True, qmicli=False))
    self.assertIs(type(self.m._ppp), modem.RmcallSession)

  def test_no_qmicli_elsewhere_stays_on_ppp(self):
    self.assertFalse(self.init_with(tici_dos=False, qmicli=False))

  def test_sim_detect_off_on_the_comma_three(self):
    self.init_with(tici_dos=True, qmicli=True)
    self.assertNotIn("AT+QSIMDET=1,0", self.m.at_log)

  def test_sim_detect_on_elsewhere(self):
    self.init_with(tici_dos=False, qmicli=True)
    self.assertIn("AT+QSIMDET=1,0", self.m.at_log)


class TestRmcall(ModemTestCase):
  """Case 5 without qmicli: the modem starts the call itself, and only AT says how it went."""
  UP = ["$QCRMCALL: 1, V4"]

  def session(self, replies):
    """replies: AT command -> lines. An unlisted command reads as a silent port, like a held lock."""
    self.sent = []
    def at(cmd):
      self.sent.append(cmd)
      return replies.get(cmd, [])
    return modem.RmcallSession(at, lambda: ["10.0.0.53"])

  def run_cmds(self, fn):
    # `ip rule del` has to fail once the rules are gone: cleanup_routes loops until it does
    def done(cmd, **kw):
      return subprocess.CompletedProcess(cmd, int(cmd[1:4] == ["ip", "rule", "del"]), stdout="", stderr="")
    with patch.object(modem.subprocess, "run", side_effect=done) as run:
      ret = fn()
    return ret, [c.args[0][1:] for c in run.call_args_list]

  def test_start_drops_a_stale_call_first(self):
    q = self.session({"AT$QCRMCALL=1,1": self.UP})
    with patch.object(modem.QMISession, "_param", return_value=""), self.assertNoLogs(level="WARNING"):
      self.run_cmds(q.start)
    self.assertEqual(self.sent, ["AT$QCRMCALL=0,1", "AT$QCRMCALL=1,1"])

  def test_refused_start_is_logged(self):
    q = self.session({})
    with patch.object(modem.QMISession, "_param", return_value=""), self.assertLogs(level="WARNING") as logs:
      self.run_cmds(q.start)
    self.assertTrue(any("QMI start-network failed" in line and "QCRMCALL" in line for line in logs.output))

  def exited(self, replies):
    q = self.session(replies)
    self.now += modem.QMI_POLL_INTERVAL + 1
    return q.has_exited()

  def test_call_up_has_not_exited(self):
    self.assertFalse(self.exited({"AT$QCRMCALL?": self.UP, "AT+CGREG?": ["+CGREG: 0,1"]}))

  def test_call_gone_has_exited(self):
    self.assertTrue(self.exited({"AT+CGREG?": ["+CGREG: 0,1"]}))

  def test_silent_port_is_not_a_dropped_call(self):
    self.assertFalse(self.exited({}))

  def test_address_without_a_call_is_not_connected(self):
    # LTE holds the default bearer's address whether or not the data call is up
    q = self.session({"AT+CGPADDR=1": ['+CGPADDR: 1,"10.44.1.2"']})
    ret, cmds = self.run_cmds(q.poll_iface)
    self.assertEqual(ret, {"connected": False, "ip_address": ""})
    self.assertEqual(cmds, [])

  def test_connected_routes_without_a_gateway(self):
    q = self.session({"AT$QCRMCALL?": self.UP, "AT+CGPADDR=1": ['+CGPADDR: 1,"10.44.1.2"']})
    ret, cmds = self.run_cmds(q.poll_iface)
    self.assertEqual(ret, {"ip_address": "10.44.1.2", "connected": True})
    self.assertIn(["ip", "addr", "add", "10.44.1.2/32", "dev", "wwan0"], cmds)
    self.assertIn(["ip", "route", "add", "default", "dev", "wwan0", "metric", "1000"], cmds)
    self.assertIn(["resolvectl", "dns", "wwan0", "10.0.0.53"], cmds)
    self.assertFalse(any("via" in c for c in cmds))

  def test_unparseable_address_installs_nothing(self):
    for reply in (['+CGPADDR: 1,"2001:db8::1"'], ["+CGPADDR: 1"], ['+CGPADDR: 1,"0.0.0.0"']):
      q = self.session({"AT$QCRMCALL?": self.UP, "AT+CGPADDR=1": reply})
      _, cmds = self.run_cmds(q.poll_iface)
      self.assertFalse(any(c[:2] == ["ip", "route"] and "add" in c for c in cmds), reply)


class TestMain(unittest.TestCase):
  def test_takes_over_from_the_os_service_first(self):
    calls = []
    with patch.object(modem.subprocess, "run", lambda cmd, **kw: calls.append(cmd)), \
         patch.object(modem, "Modem") as fake, patch.object(modem.signal, "signal"):
      fake.side_effect = lambda: calls.append("Modem()") or unittest.mock.DEFAULT
      modem.main()
    self.assertEqual(calls[:2], [["sudo", "systemctl", "stop", "modem.service"], "Modem()"])


if __name__ == "__main__":
  unittest.main()
