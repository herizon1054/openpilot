"""dp - big model manager: paths, states and requests. No network and no eGPU needed."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from dragonpilot.selfdrive.modeld.big_model import big_modeld, catalog, store

ID = "ab" * 32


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
    store.onnx_path(ID).write_bytes(b"onnx")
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
    store.onnx_path(ID).write_bytes(b"onnx")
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

  def test_alpamayo_fine_tunes_share_the_base(self):
    from openpilot.selfdrive.alpamayo import edge_c4
    root = store.alpamayo_root()
    with mock.patch.object(edge_c4.install, "ROOT", root):
      for key in store.ALPAMAYO_IDS:
        edge_c4.path(key).parent.mkdir(parents=True, exist_ok=True)
        edge_c4.path(key).write_bytes(b"x")
        self.assertFalse(edge_c4.ready(key))
      daemon = big_modeld.BigModeld(self.params)
      daemon.delete(store.ALPAMAYO_R1)
      self.assertTrue(root.is_dir())
      daemon.delete(store.ALPAMAYO_R2)
      self.assertFalse(root.exists())

  def test_every_state_has_buttons(self):
    self.assertEqual(big_modeld.actions("ready", False, True), ["select", "recompile", "delete"])
    self.assertEqual(big_modeld.actions("compiling", False, True), ["cancel"])
    self.assertEqual(big_modeld.actions("none", False, False), ["download"])
    self.assertIn("delete", big_modeld.actions("partial", False, True))

  def test_ui_and_dashy_know_every_button_and_state(self):
    from openpilot.common.basedir import BASEDIR
    for path in ("dragonpilot/selfdrive/ui/layouts/settings/big_model.py", "dragonpilot/dashy/web/dist/js/bigmodel.js"):
      with open(os.path.join(BASEDIR, path)) as f:
        text = f.read()
      for word in ("none", "partial", "starting", "downloading", "verifying", "downloaded", "waiting_egpu", "compiling", "installing", "stale", "ready",
                   "download", "resume", "compile", "recompile", "select", "delete", "cancel"):
        self.assertTrue(f"{word}: [" in text or f'"{word}": (' in text, (path, word))

  def test_index(self):
    self.assertEqual(json.loads(json.dumps(big_modeld.snapshot(self.params)))["models"][0]["id"], ID)


if __name__ == "__main__":
  unittest.main()
