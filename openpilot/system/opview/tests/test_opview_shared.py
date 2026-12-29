"""opview 共用模組測試：dplcc、dp0111pre、Candy0707 test 同一份（不依賴 aiortc / libdatachannel，也不需要 comma 硬體）。"""
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from openpilot.system.opview import common, stream


class FakeParams:
  """只認得 known 裡的參數（模擬不同分支有不同的參數表）；其他參數丟例外，同 Params 的 UnknownKeyName。"""
  def __init__(self, known=(), **values):
    self.known = set(known) | set(values)
    self.store = dict(values)

  def _check(self, key):
    if key not in self.known:
      raise KeyError(f"unknown key {key}")

  def get(self, key):
    self._check(key)
    return self.store.get(key)

  def get_bool(self, key):
    self._check(key)
    return bool(self.store.get(key, False))

  def put_bool(self, key, value, block=False):  # 新版 Params（2026-12-09 分支改成 block=True 寫入）
    self._check(key)
    self.store[key] = bool(value)


def _xyz(n):
  return SimpleNamespace(x=[0.12345] * n, y=[1.0] * n, z=[-2.0] * n)


class _NullDebug(stream.OpviewDebugLinkBase):
  def _send(self, text):
    return False


def _tracks_reader(cache):
  r = stream.OpviewTracksReader.__new__(stream.OpviewTracksReader)
  r.sock, r.name, r.cache, r.received_at, r.last_attach = object(), "radarTracks", cache, 1e18, -1.0
  return r


class TestOpviewShared(unittest.TestCase):
  # plain unittest: openpilot 1.0 has no pytest, and pytest-based branches still collect this
  def setattr(self, target, name, value):
    patcher = mock.patch.object(target, name, value)
    patcher.start()
    self.addCleanup(patcher.stop)

  # ----- common：開關 -----
  def test_opview_enabled(self):
    for params, expected in [
      (FakeParams(OpviewEnabled=True), True),                          # sunnypilot 系
      (FakeParams(dp_dev_opview=True), True),                          # dragonpilot 系
      (FakeParams(OpviewEnabled=False), False),
      (FakeParams(known=("dp_dev_opview",)), False),
      (FakeParams(), False),                                           # 兩個參數都沒有：不丟例外
    ]:
      with self.subTest(known=sorted(params.known), store=params.store):
        assert common.opview_enabled(params) is expected

  # ----- common：Auto Hold -----
  def test_auto_hold(self):
    p = FakeParams(OpviewAutoHoldState=0, OpviewAutoHoldPaused=False)
    assert common.auto_hold_status(p) == {"paused": False, "available": False, "holding": False}
    assert common.handle_auto_hold(p, {"paused": True})[0] == 409
    assert common.handle_auto_hold(p, {"paused": "x"})[0] == 400
    p.store["OpviewAutoHoldState"] = 1 | 4
    assert common.handle_auto_hold(p, {"paused": True}) == (200, {"paused": True, "available": True, "holding": True})
    assert common.handle_auto_hold(p, {"paused": False})[0] == 200
    # 分支沒有 Auto Hold 參數：不丟例外
    assert common.auto_hold_status(FakeParams()) == {"paused": False, "available": False, "holding": False}

  # ----- stream：eGPU（同一份程式碼，依參數判斷是哪一種 eGPU）-----
  def test_egpu_usbgpu(self):
    self.setattr(stream, "Params", lambda: FakeParams(UsbGpuPresent=True, UsbGpuCompiled=True))
    r = stream.OpviewEgpuReader()
    assert r.kind == "usbgpu"
    assert r.get() == {"present": True, "active": True, "loading": False, "compiled": True}

  def test_egpu_chestnut(self):
    self.setattr(stream, "Params", lambda: FakeParams(ChestnutActive=False, ChestnutLoading=True))
    r = stream.OpviewEgpuReader()
    assert r.kind == "chestnut"
    v = r.get()
    assert v["loading"] is True and v["active"] is False and v["present"] is True

  def test_egpu_none(self):
    self.setattr(stream, "Params", lambda: FakeParams())
    r = stream.OpviewEgpuReader()
    assert r.kind == "" and r.get() == {"present": False, "active": False, "loading": False, "compiled": False}

  # ----- stream：精簡欄位 -----
  def test_compact_model(self):
    m = SimpleNamespace(frameId=7, position=_xyz(3), laneLines=[_xyz(3)] * 4, laneLineProbs=[0.91234] * 4,
                        roadEdges=[_xyz(3)] * 2, roadEdgeStds=[0.5] * 2, acceleration=SimpleNamespace(x=[0.33333] * 3),
                        orientationRate=SimpleNamespace(z=[0.12345, 0.2]),
                        leadsV3=[SimpleNamespace(prob=0.23456, x=[4.0004] * 6, y=[0.1] * 6)] * 3)
    d = stream.compact_model_v2(m)
    assert d["orientationRate"] == {"z": [0.123]}
    assert d["leadsV3"][0] == {"prob": 0.235, "x": [4.0] * 6, "y": [0.1] * 6}
    json.dumps(d)

  def test_compact_fields_has_hud_fields(self):
    # 三個分支送一樣的欄位：橫向 HUD 的跟車個性、MEM / CPU / TEMP，專業模式 HUD 的 engageable
    assert "personality" in stream.OPVIEW_COMPACT_FIELDS["selfdriveState"]
    assert "engageable" in stream.OPVIEW_COMPACT_FIELDS["selfdriveState"]
    for k in ("memoryUsagePercent", "cpuUsagePercent", "maxTempC"):
      assert k in stream.OPVIEW_COMPACT_FIELDS["deviceState"]
    assert {"status", "present"} <= set(stream.OPVIEW_LEAD_FIELDS)  # dp 舊 cereal 用 status，新版用 present

  # ----- stream：主通道訊息組裝 -----
  def _outgoing(self, services):
    self.setattr(stream, "Params", lambda: FakeParams(OpviewAutoHoldState=1, UsbGpuPresent=False))
    return stream.OpviewOutgoing(services, _NullDebug)

  # ----- stream：動態 E2E（OSM）的前方目標 -----
  @staticmethod
  def _osm(**kw):
    d = dict(active=False, targetM=-1000.0, kind="", reason="none", camActive=False, camM=-1000.0, camLimitKph=0.0,
             curveActive=False, curveM=-1000.0)
    return SimpleNamespace(**{**d, **kw})

  def test_osm_items(self):
    o = self._osm(active=True, targetM=86.4, kind="signal", reason="on", camM=280.0, camLimitKph=50.0, curveM=230.0)
    assert stream.opview_osm_items(o, True) == [["signal", 86, True], ["camera", 280, False], ["curve", 230, False]]
    assert stream.opview_osm_items(o, False) == [["signal", 86, False], ["camera", 280, False], ["curve", 230, False]]
    assert stream.opview_osm_items(self._osm(targetM=-15.0, kind="rail"), True) == [["rail", -15, False]]
    assert stream.opview_osm_items(self._osm(targetM=-25.0, kind="rail", camM=800.0, camLimitKph=50.0), True) == []

  def test_osm_reader(self):
    r = stream.OpviewOsmReader.__new__(stream.OpviewOsmReader)
    r.sock, r.osm, r.received_at, r.last_attach, r.can_control = object(), None, -1e9, -1e9, False
    r.alka_sock, r.alka_armed = None, False
    r._read_can_control = lambda: True
    box = [SimpleNamespace(longitudinalPlanExt=SimpleNamespace(osmE2e=self._osm(active=True, targetM=50.0, kind="junction", reason="on")))]
    now = [100.0]
    self.setattr(stream.messaging, "recv_one_or_none", lambda _: box.pop() if box else None)
    self.setattr(stream.time, "monotonic", lambda: now[0])
    assert r.get(True) == {"items": [["junction", 50, True]], "e2e": True}
    assert r.get(True) is None                                                          # 節流
    now[0] += 0.3
    assert r.get(False) == {"items": [["junction", 50, False]], "e2e": False}           # 沒接合：只有距離
    now[0] += 0.3
    r.alka_armed = True
    assert r.get(False) == {"items": [["junction", 50, True]], "e2e": True}              # 只開 ALKA
    now[0] += 1.0
    assert r.get(True) == {"items": [], "e2e": False}                                   # plannerd 沒在送
    r.sock = None
    assert r.get(True) is None                                                          # 分支沒有這個功能：不附欄位

  def test_outgoing_encode_and_rate_limit(self):
    out = self._outgoing(["carState", "deviceState"])
    cs = SimpleNamespace(vEgo=10.0, cruiseState=SimpleNamespace(enabled=True))
    sm = {"carState": cs, "deviceState": SimpleNamespace(deviceType="tizi", maxTempC=55.0)}

    class SM(dict):
      logMonoTime = {"carState": 5, "deviceState": 6}
      valid = {"carState": True, "deviceState": True}

    s = SM(sm)
    name, enc = out.encode(s, "carState", 100.0)
    msg = json.loads(enc)
    assert name == "carState" and msg["logMonoTime"] == 5 and msg["valid"] is True
    assert msg["data"]["vEgo"] == 10.0 and msg["data"]["cruiseState"] == {"enabled": True}
    assert msg["data"]["opviewAutoHold"] == {"available": True, "paused": False, "holding": False}
    assert out.encode(s, "carState", 100.01) is None          # 30 ms 內不重送
    assert out.encode(s, "carState", 100.04) is not None
    dev = json.loads(out.encode(s, "deviceState", 100.0)[1])
    assert dev["data"]["maxTempC"] == 55.0 and "opviewEgpu" in dev["data"]

  def test_outgoing_alias_names(self):
    # 新版 upstream 改名的 service：送出時換回 opview 認得的舊名稱（舊名稱仍存在的分支不換）
    self.setattr(stream, "SERVICE_LIST", {"extrinsicsCalibration": 1, "carState": 1})
    out = self._outgoing(["extrinsicsCalibration", "carState"])
    assert out.out_name("extrinsicsCalibration") == "liveCalibration"
    assert stream.resolve_opview_services(["liveCalibration", "carState", "carState"]) == ["extrinsicsCalibration", "carState"]

  def test_pose_alias_and_compact(self):
    # 2026-12-17：姿態 livePose ↔ deviceMotion（新版改名，ordinal / 欄位相同）；精簡只送 opview 慣導用的欄位
    self.setattr(stream, "SERVICE_LIST", {"deviceMotion": 1, "carState": 1})
    assert stream.resolve_opview_services(["livePose", "carState"]) == ["deviceMotion", "carState"]
    out = self._outgoing(["deviceMotion", "carState"])
    assert out.out_name("deviceMotion") == "livePose"
    xyz = SimpleNamespace(x=0.10000000149011612, y=-0.2, z=0.3, xStd=1.0, yStd=1.0, zStd=1.0, valid=True)  # Float32 → 小數 5 位
    pose = SimpleNamespace(orientationNED=xyz, velocityDevice=xyz, accelerationDevice=xyz, angularVelocityDevice=xyz,
                           inputsOK=True, posenetOK=False, sensorsOK=True, timestamp=123, debugFilterState=None)

    class SM(dict):
      logMonoTime = {"deviceMotion": 9}
      valid = {"deviceMotion": True}

    name, enc = out.encode(SM({"deviceMotion": pose}), "deviceMotion", 100.0)
    msg = json.loads(enc)
    assert name == "livePose" and msg["type"] == "livePose" and msg["logMonoTime"] == 9
    assert msg["data"] == {"orientationNED": {"x": 0.1, "y": -0.2, "z": 0.3, "valid": True},
                           "velocityDevice": {"x": 0.1, "y": -0.2, "z": 0.3, "valid": True},
                           "angularVelocityDevice": {"x": 0.1, "y": -0.2, "z": 0.3, "valid": True},
                           "inputsOK": True, "sensorsOK": True, "posenetOK": False}
    # 舊名稱還在的分支（dplcc）：不換名，一樣精簡
    self.setattr(stream, "SERVICE_LIST", {"livePose": 1})
    assert stream.resolve_opview_services(["livePose"]) == ["livePose"]
    out2 = self._outgoing(["livePose"])
    assert out2.out_name("livePose") == "livePose"
    assert set(out2.build("livePose", pose)) == {"orientationNED", "velocityDevice", "angularVelocityDevice",
                                                 "inputsOK", "sensorsOK", "posenetOK"}

  # ----- stream：雷達點（主通道 0–45 m；沒有 measured 時不過濾）-----
  def test_tracks_measured_filter(self):
    r = _tracks_reader([(1, 10.0, 0.5, -1.0, None, None, True), (2, 12.0, 0.0, 0.0, None, None, False),
                        (3, 50.0, 0.0, 0.0, None, None, True)])
    r.poll = lambda now: None
    assert r.get() == [[1, 10.0, 0.5, -1.0]]

  def test_tracks_without_measured(self):
    r = _tracks_reader([(1, 10.0, 0.5, -1.0, None, None, None), (2, 12.0, 0.0, 0.0, None, None, None)])
    r.poll = lambda now: None
    assert [p[0] for p in r.get()] == [1, 2]

  # ----- stream：除錯通道的訂閱分批建立（每一輪 tick 最多一個，不卡主通道）-----
  def test_debug_socks_opened_one_per_tick(self):
    opened = []
    self.setattr(stream.messaging, "sub_sock", lambda name, conflate=False, **k: opened.append(name) or object())
    self.setattr(stream.messaging, "recv_one_or_none", lambda sock: None)
    self.setattr(stream.messaging, "drain_sock", lambda sock, wait_for_one=False: [])
    self.setattr(stream, "SERVICE_LIST", {s: 1 for s in ("errorLogMessage", "managerState", "deviceState", "carState",
                                                               "carControl", "carOutput", "controlsState", "liveParameters",
                                                               "onroadEvents")})
    d = _NullDebug(SimpleNamespace(cache=[], name="", dbg_rx=0, poll=lambda now: None))
    d._reset()
    d._open_socks()
    d.channel = object()
    assert opened == []                        # 接上時不建立
    n = len(d._pending_socks)
    assert n == 9
    for i in range(n):
      d.tick(1000.0 + i)
      assert len(opened) == i + 1              # 每一輪最多一個
    assert opened[:2] == ["errorLogMessage", "managerState"]
    assert d.err_sock is not None and d.dev_sock is not None and len(d.accel_socks) == 5 and "onroadEvents" in d.event_socks
    d._open_socks()                            # 重開除錯通道：已建立的不再排隊
    assert d._pending_socks == []

  # ----- stream：onroadEventsSP 是 struct（sunnypilot：OnroadEventSP { events :List(Event) }）-----
  def test_onroad_events_sp_struct(self):
    class FakeStruct:
      def __init__(self, events):
        self.events = events

    self.setattr(stream.capnp, "_DynamicStructReader", FakeStruct)
    ev = SimpleNamespace(name="wrongGear", noEntry=True, softDisable=False)
    msgs = {"onroadEvents": SimpleNamespace(onroadEvents=[ev]),
            "onroadEventsSP": SimpleNamespace(onroadEventsSP=FakeStruct([SimpleNamespace(name="laneTurnLeft", warning=True)]))}
    self.setattr(stream.messaging, "recv_one_or_none", lambda sock: msgs[sock])
    sent = []

    class D(stream.OpviewDebugLinkBase):
      def _send(self, text):
        sent.append(json.loads(text))
        return True

    d = D(SimpleNamespace(cache=[], name="", dbg_rx=0, poll=lambda now: None))
    d._reset()
    d.event_socks = {"onroadEvents": "onroadEvents", "onroadEventsSP": "onroadEventsSP"}
    d._onroad_events(100.0)
    assert sent[-1]["type"] == "opviewDebugEvents"
    assert sent[-1]["ev"][0][0] == "wrongGear" and sent[-1]["sp"][0][0] == "laneTurnLeft"

  def test_onroad_events_one_source_broken_still_sends(self):
    ev = SimpleNamespace(name="wrongGear")
    msgs = {"onroadEvents": SimpleNamespace(onroadEvents=[ev]), "onroadEventsSP": SimpleNamespace(onroadEventsSP=5)}
    self.setattr(stream.messaging, "recv_one_or_none", lambda sock: msgs[sock])
    sent = []

    class D(stream.OpviewDebugLinkBase):
      def _send(self, text):
        sent.append(json.loads(text))
        return True

    d = D(SimpleNamespace(cache=[], name="", dbg_rx=0, poll=lambda now: None))
    d._reset()
    d.event_socks = {"onroadEvents": "onroadEvents", "onroadEventsSP": "onroadEventsSP"}
    with self.assertRaises(TypeError):
      d._onroad_events(100.0)
    assert sent and sent[-1]["ev"][0][0] == "wrongGear"   # onroadEvents 照樣送出

  def test_outgoing_selfdrive_state_alert_translated(self):
    # 2026-12-25：selfdriveState 的 alertText1 / alertText2 照 comma 的語言翻好再送（alert_i18n.py）
    from openpilot.system.opview.alert_i18n import OpviewAlertTranslator, match_alert
    out = self._outgoing(["selfdriveState"])
    ss = SimpleNamespace(enabled=True, engageable=True, experimentalMode=False, alertText1="Pedal Pressed",
                         alertText2="", alertSize="small", alertStatus="normal", state="enabled", personality="standard")
    assert out.build("selfdriveState", ss)["alertText1"] == "Pedal Pressed"   # FakeParams 沒有 LanguageSetting：英文照送
    out.alert_tr = OpviewAlertTranslator(params=FakeParams(LanguageSetting="main_zh-CHT"),
                                         factory=lambda code: (lambda s: match_alert(s, {"Pedal Pressed": "踏板已踩下"})))
    d = out.build("selfdriveState", ss)
    assert d["alertText1"] == "踏板已踩下" and d["alertText2"] == "" and d["enabled"] is True


if __name__ == "__main__":
  unittest.main()
