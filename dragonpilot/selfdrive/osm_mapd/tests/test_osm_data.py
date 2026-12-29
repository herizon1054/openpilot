import hashlib
import io
import json
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from dragonpilot.selfdrive.osm_mapd import osm_data, panel
from dragonpilot.selfdrive.osm_mapd.regions import ALL, CHINA, TAIWAN, param_of, visible

FILES: dict[str, bytes] = {}
RANGES: list[str | None] = []


class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
    b = FILES.get(self.path)
    if b is None:
      self.send_error(404)
      return
    rng = self.headers.get("Range")
    RANGES.append(rng)
    start = int(rng.split("=")[1].rstrip("-")) if rng else 0
    self.send_response(206 if rng else 200)
    self.send_header("Content-Length", str(len(b) - start))
    self.end_headers()
    self.wfile.write(b[start:])

  def log_message(self, *a):
    pass


class FakeParams(dict):
  def get_bool(self, k):
    return bool(self.get(k))

  def put_bool(self, k, v, block=False):
    self[k] = v


def entry(name, data):
  return {"file": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class TestRegionData(unittest.TestCase):
  def setUp(self):
    FILES.clear()
    RANGES.clear()
    self.srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=self.srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{self.srv.server_port}"
    self.publish(b"BJ1" * 1000)
    tw, gnd = b"TW" * 5000, b"G" * 300
    FILES["/tw/tw_roads.bin.gz"], FILES["/tw/tw_roads_ground.bin.gz"] = tw, gnd
    FILES["/tw/tw_signals.json"] = json.dumps({"osm_date": "2026-12-22T04:00:00Z", "roads": entry("tw_roads.bin.gz", tw),
                                               "ground": entry("tw_roads_ground.bin.gz", gnd)}).encode()
    self.tmp = tempfile.TemporaryDirectory()
    self.p = FakeParams()
    self.lang = "zh-CHS"
    patches = [mock.patch.object(osm_data, "TW_BASE", base + "/tw"), mock.patch.object(osm_data, "CN_BASE", base + "/cn"),
               mock.patch.object(osm_data, "CAM_MANIFEST", base + "/cam.json")]
    self.base = base
    for x in patches:
      x.start()
      self.addCleanup(x.stop)
    self.new()

  def tearDown(self):
    self.srv.shutdown()
    self.srv.server_close()
    self.tmp.cleanup()

  def new(self):
    self.d = osm_data.RegionData(self.p, Path(self.tmp.name), lambda: self.lang)

  def publish(self, data, version="20261216"):
    FILES[f"/cn/bj-{version}.opj"] = data
    FILES["/cn/roads.json"] = json.dumps({"maps": [{"id": "beijing", "version": version, **entry(f"bj-{version}.opj", data)}]}).encode()

  def publish_cameras(self, text):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
      info = tarfile.TarInfo("cam_23.50_120.25.json.gz")
      info.size = len(text)
      t.addfile(info, io.BytesIO(text))
    b = buf.getvalue()
    FILES["/cam.tgz"] = b
    FILES["/cam.json"] = json.dumps({"artifacts": [{"region_id": "TW", "download_url": self.base + "/cam.tgz", "size_bytes": len(b),
                                                    "sha256": hashlib.sha256(b).hexdigest()}]}).encode()

  def files(self):
    return sorted(str(f.relative_to(self.tmp.name)) for f in Path(self.tmp.name).rglob("*") if f.is_file())

  def test_language_visibility(self):
    self.assertEqual(visible("zh-CHT"), (TAIWAN,))
    self.assertEqual(visible("zh-CHS"), CHINA)
    self.assertEqual(visible("en"), ALL)
    self.assertEqual(len(CHINA), 31)

  def test_first_use_downloads_taiwan_only_for_traditional_chinese(self):
    self.d.step()
    self.assertEqual(self.files(), [])
    self.lang = "zh-CHT"
    self.d.step()
    self.assertEqual(list(self.d.installed()), [TAIWAN])
    self.p.put_bool(param_of(TAIWAN), False)   # 使用者刪除後不會自己再下載
    (Path(self.tmp.name) / "roads/tw_roads.abcd1234.bin").write_bytes(b"x")
    for _ in range(3):
      self.d.step()
    self.assertEqual(self.files(), ["installed.json"])

  def test_download_delete(self):
    self.p.put_bool(param_of("beijing"), True)
    self.d.step()
    self.assertEqual(self.d.status(), {"beijing": {"version": "20261216", "size": 3000}})
    self.p.put_bool(param_of("beijing"), False)
    self.d.step()
    self.assertEqual((self.files(), self.d.status()), (["installed.json"], {}))

  def test_update_only_when_parked(self):
    self.p.put_bool(param_of("beijing"), True)
    self.d.step()
    self.publish(b"BJ2" * 2000, "20270120")
    self.new()
    self.d.onroad = True
    self.d.step()
    self.assertEqual(self.d.installed()["beijing"]["version"], "20261216")
    self.d.onroad = False
    self.d.step()
    self.assertEqual(self.d.installed()["beijing"]["version"], "20270120")

  def test_resume_and_bad_checksum(self):
    self.p.put_bool(param_of("beijing"), True)
    data = FILES["/cn/bj-20261216.opj"]
    cn = Path(self.tmp.name) / "cn"
    cn.mkdir()
    part = cn / f"beijing.opj.{hashlib.sha256(data).hexdigest()[:8]}.part"
    part.write_bytes(data[:1000])
    self.d.step()
    self.assertIn("bytes=1000-", RANGES)
    self.assertEqual((cn / "beijing.opj").read_bytes(), data)
    # 伺服器內容和清單不符：不能換上，也不能弄壞已裝好的
    self.publish(b"new" * 1000, "20270120")
    FILES["/cn/bj-20270120.opj"] = b"bad" * 1000
    self.new()
    self.d.step()
    self.assertEqual((cn / "beijing.opj").read_bytes(), data)
    self.assertEqual(self.d.installed()["beijing"]["version"], "20261216")

  def test_turned_off_while_downloading(self):
    self.p.put_bool(param_of("beijing"), True)
    real = osm_data.download

    def off_midway(url, dst, size, sha, keep_going):
      self.p.put_bool(param_of("beijing"), False)
      real(url, dst, size, sha, keep_going)
    with mock.patch.object(osm_data, "download", off_midway):
      self.d.step()
    self.d.step()
    self.assertEqual(self.files(), [])

  def test_pending_delete_when_feature_is_off(self):
    d = Path(self.tmp.name)
    self.assertFalse(osm_data.pending_delete(self.p, d))
    self.p.put_bool(param_of("beijing"), True)
    self.d.step()
    self.assertFalse(osm_data.pending_delete(self.p, d))
    self.p.put_bool(param_of("beijing"), False)
    self.assertTrue(osm_data.pending_delete(self.p, d))
    self.d.delete_unwanted([])
    self.assertFalse(osm_data.pending_delete(self.p, d))

  def test_cameras_follow_taiwan(self):
    self.publish_cameras(b"v1")
    self.p.put_bool(param_of("beijing"), True)
    self.d.step()
    self.assertFalse((Path(self.tmp.name) / "cameras").exists())     # 只有中國的資料時不下載
    self.p.put_bool(param_of(TAIWAN), True)
    for _ in range(3):
      self.d.step()
    cam = Path(self.tmp.name) / "cameras/cam_23.50_120.25.json.gz"
    self.assertEqual(cam.read_bytes(), b"v1")
    self.publish_cameras(b"v2")
    self.d._cam_next, self.d.onroad = 0.0, True
    self.d.step()
    self.assertEqual(cam.read_bytes(), b"v2")
    self.p.put_bool(param_of(TAIWAN), False)
    self.d.step()
    self.assertEqual(self.files(), ["cn/beijing.opj", "installed.json"])

  def test_no_internet_then_retry(self):
    self.p.put_bool(param_of("beijing"), True)
    with mock.patch.object(osm_data, "CN_BASE", "http://127.0.0.1:1"):
      self.d.step()
    self.d.step()
    self.assertEqual(self.d.status(), {"beijing": {"waiting": True}})
    self.d._retry_at.clear()
    self.d.step()
    self.assertIn("version", self.d.status()["beijing"])

  def test_manual_check(self):
    self.p.put_bool(param_of("beijing"), True)
    self.d.step()

    def check(steps=2):
      panel.request_check(self.p)
      for _ in range(steps):
        self.d.step()
      return self.d.check
    self.assertEqual(check(), "latest")
    self.publish(b"BJ2" * 2000, "20270120")
    self.d.step()
    self.assertEqual(self.d.installed()["beijing"]["version"], "20261216")   # 不到 24 小時，不按就不更新
    self.d.onroad = True
    self.assertEqual(check(), "latest")                                      # 行車中：先記著
    self.assertTrue(self.p.get_bool(osm_data.CHECK_PARAM))
    self.d.onroad = False
    self.d.step()
    self.d.step()
    self.assertEqual((self.d.check, self.d.installed()["beijing"]["version"]), ("updated", "20270120"))
    with mock.patch.object(osm_data, "CN_BASE", "http://127.0.0.1:1"):
      self.assertEqual(check(), "failed")
    self.assertEqual(check(), "latest")                                      # 再按一次立刻重試


class TestPanel(unittest.TestCase):
  def setUp(self):
    x = mock.patch.object(panel, "tr", lambda s: s)   # 不受裝置目前語言影響
    x.start()
    self.addCleanup(x.stop)

  def state(self, **params):
    p = FakeParams({"IsOffroad": True, "dp_lon_osm_e2e": True, "dp_lon_lbm": True, param_of("beijing"): True} | params)
    return panel.MapState(p, "zh-CHS")

  def test_rows(self):
    done = {"version": "20261216", "size": 23e6}
    for on, st, action, value in ((False, {}, "download", ""), (True, {"waiting": True}, "cancel", "Waiting for internet"),
                                  (True, {"pct": 40}, "cancel", "Downloading 40%"), (True, done, "delete", "20261216  23 MB"),
                                  (True, done | {"pct": 5}, "delete", "Downloading 5%"), (False, done, "download", "Deleting")):
      row = self.state(**{param_of("beijing"): on, "OsmMapdRegionStatus": {"beijing": st}}).row("beijing")
      self.assertEqual((row.action, row.value), (action, value))

  def test_check_button(self):
    ok = {"OsmMapdRegionStatus": {"beijing": {"version": "1", "size": 1}}}
    self.assertTrue(self.state(**ok).can_check)
    for off in ({"IsOffroad": False}, {osm_data.CHECK_PARAM: True}, {"OsmMapdRegionStatus": {}}, {param_of("beijing"): False}):
      self.assertFalse(self.state(**(ok | off)).can_check, off)
    with mock.patch.object(panel, "installed_regions", lambda: {"beijing": {"version": "1", "size": 1}}):   # 功能關著：看檔案，仍可刪除
      s = self.state(dp_lon_osm_e2e=False)
      self.assertEqual((s.can_check, s.row("beijing").action), (False, "delete"))


if __name__ == "__main__":
  unittest.main()
