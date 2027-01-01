# Copyright (c) 2026, Rick Lan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, and/or sublicense,
# for non-commercial purposes only, subject to the following conditions:
#
# - The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
# - Commercial use (e.g. use in a product, service, or activity intended to
#   generate revenue) is prohibited without explicit written permission from
#   the copyright holder.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
# PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Tier 1 — HTTP contract tests (black-box, via a real serverd subprocess).

These assert the wire contract, not aiohttp internals, so they are the intended
acceptance suite for the aiohttp -> stdlib+SSE refactor.
"""

from openpilot.common.test import OpenpilotTestCase
from dragonpilot.dashy.tests.helpers import car_params_bytes, server, server_factory  # noqa: F401


class TestDashyEndpoints(OpenpilotTestCase):
  def test_init_shape(self, server):  # noqa: F811
    d = server.get_json("/api/init")
    assert {"dp_dev_dashy", "isOffroad", "i18n"} <= set(d)
    assert isinstance(d["i18n"], dict)

  def test_settings_shape_and_brand_gating(self, server):  # noqa: F811
    d = server.get_json("/api/settings")
    assert isinstance(d.get("settings"), list) and d["settings"]
    for sec in d["settings"]:
      assert "title" in sec and isinstance(sec.get("settings"), list)
    assert "languages" in d and "i18n" in d
    titles = [s["title"] for s in d["settings"]]
    # seeded brand is toyota -> non-matching brand sections must be hidden
    assert not any(t in ("Honda", "HKG", "VAG", "Mazda") for t in titles)

  def test_unknown_param_is_403(self, server):  # noqa: F811
    st, _ = server.post_json("/api/settings/params/NotARealParam", {"value": True})
    assert st == 403

  def test_param_roundtrip(self, server):  # noqa: F811
    ok = (True, "1", 1, "true")
    st, _ = server.post_json("/api/settings/params/IsMetric", {"value": True})
    assert st == 200
    got = server.poll_json("/api/settings/params/IsMetric", lambda d: d.get("value") in ok)
    assert got["value"] in ok

  def test_needs_restart_triggers_onroad_cycle(self, server):  # noqa: F811
    settings = server.get_json("/api/settings")["settings"]
    key = next((it["key"] for sec in settings for it in sec["settings"] if it.get("needs_restart") and str(it.get("type", "")).startswith("toggle")), None)
    if not key:
      self.skipTest("no needs_restart param in the served settings schema")
    server.post_json(f"/api/settings/params/{key}", {"value": True})
    assert server.poll_param("OnroadCycleRequested", True) is True

  def test_lon_mode(self, server_factory):  # noqa: F811
    def items(srv):
      return [it for sec in srv.get_json("/api/settings")["settings"] for it in sec["settings"] if it["key"].startswith(("dp_lon_mode", "AlphaLong"))]

    assert [it["key"] for it in items(server_factory(car_brand=None))] == ["dp_lon_mode_unknown"]
    assert [it["key"] for it in items(server_factory(car_brand="toyota", op_long=True))] == ["dp_lon_mode"]
    assert [it["key"] for it in items(server_factory(car_brand="mazda", op_long=False))] == ["dp_lon_mode_stock_only"]

    dev = next(sec for sec in server_factory().get_json("/api/settings")["settings"] if sec["title"] == "Developer")
    keys = [it["key"] for it in dev["settings"]]
    assert keys.index("dp_lon_mode") == keys.index("LongitudinalManeuverMode") + 1 == keys.index("ShowDebugInfo") - 1

    from dragonpilot.dashy.dashy_server.params_util import eval_condition
    from dragonpilot.settings import SETTINGS
    declared = [it for sec in SETTINGS for it in sec["settings"] if it["key"].startswith(("dp_lon_mode", "AlphaLong"))]
    shown = {caps: [len(it["options"]) for it in declared if eval_condition(it["condition"], {"DASHY": True, "dpLonCaps": caps})] for caps in range(5)}
    assert shown == {0: [1], 1: [1], 2: [1], 3: [2], 4: [2]}

    srv = server_factory(params={"IsEngaged": True})
    assert srv.post_json("/api/settings/params/dp_lon_mode", {"value": 1})[0] == 409
    assert srv.param("OnroadCycleRequested") is False
    assert srv.post_json("/api/settings/params/dp_lon_mode_stock_only", {"value": 0})[0] == 403
    srv = server_factory()
    assert srv.post_json("/api/settings/params/dp_lon_mode", {"value": 0})[0] == 200
    assert srv.post_json("/api/settings/params/AlphaLongitudinalEnabled", {"value": 1})[0] == 200
    assert srv.poll_json("/api/settings/params/AlphaLongitudinalEnabled", lambda d: d["value"] == 1)["value"] == 1
    assert srv.poll_param("OnroadCycleRequested", True) is True

  def test_files_listing_and_traversal_blocked(self, server):  # noqa: F811
    names = [f["name"] for f in server.get_json("/api/files?path=/")["files"]]
    assert "drive1.txt" in names and "drive2.txt" in names
    assert server.status("/api/files?path=../../../../etc") == 404

  def test_no_cache_headers_on_assets(self, server):  # noqa: F811
    try:
      r = server.get("/index.html")
    except Exception:
      self.skipTest("web/dist not built")
    assert "no-cache" in r.headers.get("Cache-Control", "") or "no-store" in r.headers.get("Cache-Control", "")

  def test_opview_assist_endpoint(self, server):  # noqa: F811
    st, _ = server.post_json("/api/opview/assist", {"unix_ms": 1})
    assert st == 409   # opview is off
    st, _ = server.post_json("/api/settings/params/dp_dev_opview", {"value": True})
    assert st == 200
    server.poll_param("dp_dev_opview")
    d = server.get_json("/api/opview/assist")
    assert set(d) == {"time", "need_time", "need_agps"}
    for bad in ({}, {"unix_ms": "1"}, {"unix_ms": 1}, {"unix_ms": 1798560000000, "agps": "%%"}):
      st, body = server.post_json("/api/opview/assist", bad)
      assert st == 400 and "error" in body

  def test_auto_hold_endpoint(self, server):  # noqa: F811
    # GET shape
    d = server.get_json("/api/auto_hold")
    assert set(d) == {"paused", "available", "holding"}
    # invalid body -> 400
    st, _ = server.post_json("/api/auto_hold", {"paused": "yes"})
    assert st == 400
    # resume always allowed
    st, body = server.post_json("/api/auto_hold", {"paused": False})
    assert st == 200 and body["paused"] is False
    # pause only when card reports available; otherwise 409
    st, body = server.post_json("/api/auto_hold", {"paused": True})
    assert st in (200, 409)
    if st == 409:
      assert "error" in body

  def test_longitudinal_sections_follow_the_mode(self, server_factory):  # noqa: F811
    server = server_factory(params={"CarParamsPersistent": car_params_bytes("toyota", True)})
    titles = lambda d: {s["title"] for s in d["settings"]}
    sections = {"Longitudinal", "OSM/E2E"}
    assert sections <= titles(server.get_json("/api/settings"))
    for mode, shown in ((0, set()), (1, sections)):
      assert server.post_json("/api/settings/params/dp_lon_mode", {"value": mode})[0] == 200
      assert server.poll_json("/api/settings", lambda d, shown=shown: titles(d) & sections == shown)
      assert "Developer" in titles(server.get_json("/api/settings"))

  def test_big_models_endpoint(self, server_factory):  # noqa: F811
    # dp - big model manager: the list, and requests only while parked
    model_id = "ab" * 32
    server = server_factory(params={"IsOffroad": False})
    body = server.get_json("/api/big_models")
    assert {"models", "selected", "offroad", "egpu", "busy"} <= body.keys()
    assert body["models"][0]["id"].startswith("b42fec8f") and "download" in body["models"][0]["actions"]
    assert server.post_json("/api/big_models", {"action": "download", "id": model_id})[0] == 409

    server = server_factory(params={"IsOffroad": True})
    for bad in ({"action": "download"}, {"action": "download", "id": "../../etc"}, {"action": "format", "id": model_id}, {}):
      assert server.post_json("/api/big_models", bad)[0] == 400, bad
    assert server.post_json("/api/big_models", {"action": "download", "id": model_id})[0] == 200
    assert server.post_json("/api/big_models", {"action": "select", "id": model_id})[0] == 200
    assert server.poll_json("/api/big_models", lambda d: d["selected"] == model_id)["selected"] == model_id
    assert server.post_json("/api/big_models", {"action": "select", "id": ""})[0] == 200
    assert server.poll_json("/api/big_models", lambda d: d["selected"] == "")["selected"] == ""

  def test_vehicle_model_names(self, server_factory):  # noqa: F811
    name = "Toyota Corolla Cross Hybrid (Taiwan only) 2026"
    srv = server_factory(params={"dp_dev_model_options": {"Toyota": [[name, "TOYOTA_COROLLA_TSS2"]]}})
    d = srv.get_json("/api/models")
    assert d["model_options"] == {"Toyota": [[name, "TOYOTA_COROLLA_TSS2"]]}
    assert (d["selected_model"], d["selected_name"]) == ("", "")

    srv.post_json("/api/models/select", {"selected_model": "TOYOTA_COROLLA_TSS2", "selected_name": name})
    d = srv.poll_json("/api/models", lambda d: d["selected_name"] == name)
    assert (d["selected_model"], d["selected_name"]) == ("TOYOTA_COROLLA_TSS2", name)

    # an older client only sends the platform: the previous name must not stick
    srv.post_json("/api/models/select", {"selected_model": "HONDA_FIT_4G"})
    d = srv.poll_json("/api/models", lambda d: d["selected_model"] == "HONDA_FIT_4G")
    assert d["selected_name"] == "HONDA_FIT_4G"

    srv.post_json("/api/models/select", {"selected_model": ""})
    d = srv.poll_json("/api/models", lambda d: d["selected_model"] == "")
    assert d["selected_name"] == ""

  def test_reboot_is_refused_while_engaged(self, server_factory):  # noqa: F811
    server = server_factory(params={"IsEngaged": True})
    assert server.post_json("/api/settings/params/DoReboot", {"value": True})[0] == 409
