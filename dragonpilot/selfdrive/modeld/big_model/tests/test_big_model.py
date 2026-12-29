"""dp - big model manager: paths, states and requests. No network and no eGPU needed."""
import io
import json
import os
import pickle
import shutil
import struct
import tempfile
import types
import unittest
from unittest import mock

from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from dragonpilot.selfdrive.modeld.big_model import big_modeld, catalog, compile_env, egpu, plain_model, store

ID = "ab" * 32
LIST = catalog.models  # setUp replaces it


class TestBigModel(unittest.TestCase):
  def setUp(self):
    self.root = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
    env = mock.patch.dict(os.environ, {"DP_BIG_MODEL_ROOT": self.root})
    env.start()
    self.addCleanup(env.stop)
    prefix = OpenpilotPrefix()
    prefix.__enter__()
    self.addCleanup(prefix.__exit__, None, None, None)
    self.params = Params()
    self.model = catalog.BigModel(id=ID, name="Test", size=10)
    models = mock.patch.object(catalog, "models", lambda: [self.model])
    models.start()
    self.addCleanup(models.stop)

  def state(self) -> str:
    return big_modeld.snapshot(self.params)["models"][0]["state"]

  def compiled(self) -> None:
    store.model_dir(ID).mkdir(parents=True, exist_ok=True)
    store.source_path(ID).write_bytes(b"onnx")
    store.pkl_path(ID).write_bytes(b"pickle")
    store.write_json(store.model_dir(ID) / "compiled.json", {"version": store.ARTIFACT_VERSION, "tinygrad": store.tinygrad_id(), "size": 6})

  def test_ids_cannot_leave_the_folder(self):
    for bad in ("", "..", "../" + ID, ID[:-1], ID.upper(), None, 5):
      with self.assertRaises(ValueError):
        store.model_dir(bad)
    with self.assertRaises(ValueError):
      big_modeld.request(self.params, "delete", "../../data")
    with self.assertRaises(ValueError):
      big_modeld.request(self.params, "format", ID)

  def test_states(self):
    self.assertEqual(self.state(), "none")
    store.model_dir(ID).mkdir(parents=True)
    (store.model_dir(ID) / "model.onnx.part.json").write_text("{}")
    self.assertEqual(self.state(), "partial")
    store.source_path(ID).write_bytes(b"onnx")
    self.assertEqual(self.state(), "downloaded")
    self.compiled()
    self.assertEqual(self.state(), "ready")

  def test_only_a_complete_current_compile_drives(self):
    big_modeld.request(self.params, "select", ID)
    self.assertIsNone(store.ready_model(self.params))
    self.compiled()
    self.assertEqual(store.ready_model(self.params), ID)
    store.pkl_path(ID).write_bytes(b"cut")  # power lost while writing
    self.assertIsNone(store.ready_model(self.params))
    self.compiled()
    info = store.compiled_info(ID)
    store.write_json(store.model_dir(ID) / "compiled.json", {**info, "tinygrad": "0" * 40})  # openpilot was updated
    self.assertIsNone(store.ready_model(self.params))
    self.assertEqual(self.state(), "stale")

  def test_delete_also_deselects(self):
    self.compiled()
    big_modeld.request(self.params, "select", ID)
    big_modeld.request(self.params, "delete", ID)
    daemon = big_modeld.BigModeld(self.params)
    daemon.handle_request()
    self.assertFalse(store.model_dir(ID).exists())
    self.assertIsNone(store.selected(self.params))

  def test_next_download_waits_for_the_compile(self):
    other = "cd" * 32
    daemon = big_modeld.BigModeld(self.params)
    daemon.waiting.add(other)
    with mock.patch.object(daemon, "_run"):
      daemon.start(ID)
      self.assertIsNone(daemon.worker)
      daemon.start(ID, compile_only=True)
      self.assertIsNotNone(daemon.worker)
      daemon.worker.join()
    daemon.worker, daemon.job = None, {}
    daemon.delete(other)  # gives up on it
    with mock.patch.object(daemon, "_run"):
      daemon.start(ID)
      self.assertIsNotNone(daemon.worker)

  def test_a_removed_model_picked_before_the_update_never_drives(self):
    self.params.put(store.SELECTED_PARAM, "alpamayo2-c4-r2", block=True)
    self.assertIsNone(store.selected(self.params))
    self.assertIsNone(store.ready_model(self.params))
    self.assertEqual(big_modeld.snapshot(self.params)["selected"], "")

  def test_lat2v2_is_downloaded_from_its_own_address(self):
    self.assertTrue(store.valid_id(store.LAT2V2_ID))
    self.assertEqual(store.source_path(store.LAT2V2_ID).name, "model.plain")
    daemon = big_modeld.BigModeld(self.params)
    with mock.patch.object(big_modeld.download, "download") as download, mock.patch.object(daemon, "_egpu_ready", lambda: False):
      daemon._run(catalog.LAT2V2, False)
    self.assertEqual((download.call_args.args[0], download.call_args.args[-1]), (store.LAT2V2_ID, catalog.LAT2V2_URL))
    self.assertEqual(daemon.waiting, {store.LAT2V2_ID})

  def test_comma_three_port_becomes_a_host_only_when_idle(self):
    mode, model = os.path.join(self.root, "mode"), os.path.join(self.root, "model")
    runs = []
    with mock.patch.object(egpu, "PORT_MODE", egpu.Path(mode)), mock.patch.object(egpu, "MODEL_PATH", egpu.Path(model)), \
         mock.patch.object(egpu.subprocess, "run", lambda *a, **k: runs.append(k["input"]) or mock.Mock(returncode=0)):
      for device, state, pc, expected in (("comma tici", "none", False, True), ("comma tici", "host", False, False),
                                          ("comma tici", "none", True, False), ("comma tizi", "none", False, False), ("comma mici", "none", False, False)):
        with open(mode, "w") as f, open(model, "w") as g:
          f.write(state + "\n")
          g.write(device)
        with mock.patch.object(egpu, "usb_host_connected", lambda pc=pc: pc):
          self.assertEqual(egpu.use_port_as_host(), expected, (device, state, pc))
    self.assertEqual(runs, [b"host"])

  def test_waits_for_the_pcie_link(self):
    with mock.patch.object(egpu.time, "sleep", lambda s: None):
      states = [None, 0x10, egpu.LTSSM_L0]  # does not answer yet, training, up
      with mock.patch.object(egpu, "pcie_state", lambda: states.pop(0)):
        self.assertTrue(egpu.wait_for_pcie(60.))
      with mock.patch.object(egpu, "pcie_state", lambda: None):
        self.assertFalse(egpu.wait_for_pcie(0.))

  def test_compile_waits_without_power(self):
    store.model_dir(ID).mkdir(parents=True)
    store.source_path(ID).write_bytes(b"onnx")
    daemon = big_modeld.BigModeld(self.params)
    with mock.patch.object(daemon, "_egpu_ready", lambda: True), mock.patch.object(egpu, "wait_for_pcie", lambda *a: False), \
         mock.patch.object(daemon, "_compile") as compiled:
      daemon._run(self.model, True)
      compiled.assert_not_called()
    self.assertEqual((daemon.waiting, daemon.errors, daemon.powered), ({ID}, {}, False))
    self.assertGreater(daemon.next_power_check, 0)

  def test_modeld_cache_survives_a_reboot_without_a_compile(self):
    self.assertIsNone(store.persistent_cache(self.params))  # no big model: nothing is created
    self.assertFalse(store.cache_dir().exists())
    big_modeld.request(self.params, "select", store.BUILTIN_ID)
    self.assertEqual(store.persistent_cache(self.params), store.cache_dir())
    self.assertTrue(store.cache_dir().is_dir())
    self.params.remove(store.SELECTED_PARAM)
    self.assertEqual(store.persistent_cache(self.params), store.cache_dir())  # as before: a cache that exists is used

  def test_reads_gpu_firmware_without_a_content_size(self):
    class Decompressor:
      def stream_reader(self, data):
        return io.BytesIO(b"firmware from " + data)

    def decompress(data):  # what zstandard does for a frame without its content size
      raise RuntimeError("could not determine content size in frame header")
    fake = types.SimpleNamespace(ZstdDecompressor=Decompressor, decompress=decompress)
    with mock.patch.dict("sys.modules", {"zstandard": fake}):
      egpu.patch_fetch_fw()
      from zstandard import decompress as used_by_tinygrad
      self.assertEqual(used_by_tinygrad(b"zst"), b"firmware from zst")

  def test_compile_limits(self):
    self.assertEqual((compile_env.FLAGS["AM_POWER_LIMIT"], compile_env.FLAGS["PARALLEL"]), ("100", "0"))

  def test_builtin_is_ready_only_with_its_file_and_tinygrad(self):
    path = store.Path(self.root) / "big_driving_tinygrad.pkl"
    self.model = catalog.BigModel(id=store.BUILTIN_ID, name="Springbock", size=10)
    with mock.patch.object(store, "BUILTIN_PKL", path), mock.patch.object(store, "BUILTIN_SIZE", 6), \
         mock.patch.object(store, "BUILTIN_TINYGRAD", store.tinygrad_id()):
      path.write_bytes(b"version https://git-lfs")  # LFS pointer
      self.assertEqual(self.state(), "none")
      path.write_bytes(b"pickle")
      row = big_modeld.snapshot(self.params)["models"][0]
      self.assertEqual((row["state"], row["actions"]), ("ready", ["select"]))
      big_modeld.request(self.params, "select", store.BUILTIN_ID)
      self.assertEqual((store.ready_model(self.params), store.pkl_path(store.BUILTIN_ID)), (store.BUILTIN_ID, path))
      with mock.patch.object(store, "BUILTIN_TINYGRAD", "0" * 40):
        self.assertIsNone(store.ready_model(self.params))

  def test_builtin_matches_the_checkout(self):
    from openpilot.common.basedir import BASEDIR
    pointer = store.subprocess.run(["git", "-C", BASEDIR, "cat-file", "blob", f"HEAD:{store.BUILTIN_PKL.relative_to(BASEDIR)}"],
                                   capture_output=True, text=True, check=False).stdout
    if not pointer:
      self.skipTest("no git")
    self.assertIn(f"size {store.BUILTIN_SIZE}", pointer)
    self.assertEqual(store.tinygrad_id(), store.BUILTIN_TINYGRAD)

  def test_every_state_has_buttons(self):
    self.assertEqual(big_modeld.actions("ready", True), ["select", "recompile", "delete"])
    self.assertEqual(big_modeld.actions("compiling", True), ["cancel"])
    self.assertEqual(big_modeld.actions("none", False), ["download"])
    self.assertIn("delete", big_modeld.actions("partial", True))

  def test_ui_and_dashy_know_every_button_and_state(self):
    from openpilot.common.basedir import BASEDIR
    for path in ("dragonpilot/selfdrive/ui/layouts/settings/big_model.py", "dragonpilot/dashy/web/dist/js/bigmodel.js"):
      with open(os.path.join(BASEDIR, path)) as f:
        text = f.read()
      for word in ("none", "partial", "starting", "downloading", "verifying", "downloaded", "waiting_egpu", "compiling", "stale", "ready",
                   "download", "resume", "compile", "recompile", "select", "delete", "cancel"):
        self.assertTrue(f"{word}: [" in text or f'"{word}": (' in text, (path, word))

  def test_index(self):
    self.assertEqual(json.loads(json.dumps(big_modeld.snapshot(self.params)))["models"][0]["id"], ID)

  def test_models_only_sunnypilot_has_are_listed(self):
    def bundle(ref, oid, **changes):
      uri = {"url": catalog.SUNNYPILOT_FILES + "x/model.pkl", "sha256": oid} | changes
      return {"ref": ref, "display_name": f"Model {ref[0]}", "is_big": True, "build_time": "2026-12-28T20:38:31Z",
              "models": [{"type": "chunked", "artifact": {"download_uri": uri}}]}
    has_onnx, only_plain, fidx = "a" * 40, "b" * 40, next(iter(catalog.PLAIN_INPUTS))
    index = {"schema": 1, "refs": {has_onnx: {"oid": "11" * 32, "size": 5}},
             "models": [{"ref": has_onnx, "oid": "11" * 32, "size": 5, "name": "Old", "build_time": "2026-12-01T00:00:00Z"}]}
    sunnypilot = {"bundles": [bundle(has_onnx, "22" * 32), bundle(only_plain, "33" * 32), bundle(fidx, "44" * 32), bundle("c" * 40, "../55"),
                              bundle("d" * 40, "66" * 32, url="https://example.com/model.pkl"), {"ref": None}, bundle("e" * 40, "77" * 32)]}
    pages = {catalog.INDEX_URL: index, catalog.SUNNYPILOT_URL: sunnypilot}
    sizes = {"33" * 32: 7, "44" * 32: 8, "77" * 32: 0}  # 0: not a plain file
    probed = []

    def plain_size(_):
      probed.append(1)
      return list(sizes.values())[len(probed) - 1]
    with mock.patch.object(catalog, "models", LIST), mock.patch.object(catalog, "plain_size", plain_size), \
         mock.patch.object(catalog, "_get", lambda url: io.BytesIO(json.dumps(pages[url]).encode())):
      models = catalog.refresh()
      self.assertEqual([m.id for m in models], [store.LAT2V2_ID, "33" * 32, "44" * 32, "11" * 32])
      self.assertEqual((models[1].size, bool(models[1].url), bool(models[3].url), models[2].input_values), (7, True, False, {"fidx": 3.0}))
      # one address does not answer: the others stay listed, and the error asks for another try
      sunnypilot["bundles"].append(bundle("f" * 40, "88" * 32))
      with mock.patch.object(catalog, "plain_size", side_effect=OSError("429")), self.assertRaises(OSError):
        catalog.refresh()
      self.assertEqual([m.id for m in catalog.models()], [store.LAT2V2_ID, "33" * 32, "44" * 32, "11" * 32])
      # comma publishes its ONNX later: only that one is listed
      index["refs"][only_plain] = {"oid": "11" * 32, "size": 5}
      store.write_json(store.root() / "index.json", index)
      self.assertNotIn("33" * 32, [m.id for m in catalog.models()])

  def test_plain_download_keeps_its_name_and_address(self):
    model = catalog.BigModel(id=ID, name="Plain", size=10, url=catalog.SUNNYPILOT_FILES + "x")
    daemon = big_modeld.BigModeld(self.params)
    with mock.patch.object(big_modeld.download, "download") as download, mock.patch.object(daemon, "_egpu_ready", lambda: False):
      daemon._run(model, False)
    self.assertEqual((download.call_args.args[2].name, download.call_args.args[-1]), ("model.plain", model.url))
    self.assertEqual(LIST()[-1].url, model.url)  # in neither list any more: a download that stopped can still go on

  def test_list_starts_with_lat2v2(self):
    store.model_dir(store.LAT2V2_ID).mkdir(parents=True)
    self.assertEqual([m.id for m in LIST()], [store.LAT2V2_ID])


class TestPlainModel(unittest.TestCase):
  def file(self, data: bytes) -> str:
    handle, path = tempfile.mkstemp()
    self.addCleanup(os.unlink, path)
    with os.fdopen(handle, "wb") as f:
      f.write(data)
    return path

  def test_refuses_other_files_and_code(self):
    onnx = self.file(b"\x08\x0aonnx")
    self.assertFalse(plain_model.is_plain(onnx))
    with self.assertRaises(plain_model.PlainFormatError):
      plain_model.read(onnx)
    extras = pickle.dumps(os.system)
    header = json.dumps({"extras": [0, len(extras)], "parts": [{"key": "run", "header": {}, "blob": [0, 0]}]}).encode()
    start = len(plain_model.MAGIC) + 8 + len(header)
    path = self.file(plain_model.MAGIC + struct.pack("<Q", len(header)) + header + bytes(-start % plain_model.ALIGNMENT) + extras)
    self.assertTrue(plain_model.is_plain(path))
    with self.assertRaises(pickle.UnpicklingError):
      plain_model.read(path)


if __name__ == "__main__":
  unittest.main()
