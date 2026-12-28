import builtins
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware.comma import agnos

MANIFEST = os.path.join(BASEDIR, "openpilot/common/hardware/comma/agnos.json")
TICI_MANIFEST = os.path.join(BASEDIR, "dragonpilot/system/hardware/agnos_tici.json")
real_open = builtins.open


class TestAgnosPartitions(unittest.TestCase):
  def _partitions(self, device, tici_manifest=TICI_MANIFEST):
    def fake_open(path, *args, **kwargs):
      if path == "/sys/firmware/devicetree/base/model":
        return io.StringIO(f"comma {device}\x00")
      if path == "/data/openpilot/dragonpilot/system/hardware/agnos_tici.json":
        path = tici_manifest
      return real_open(path, *args, **kwargs)

    with real_open(MANIFEST) as f:
      manifest = json.load(f)
    with mock.patch("builtins.open", fake_open):
      return manifest, agnos.restore_partitions(manifest)

  def test_3x_and_four_use_the_manifest(self):
    for device in ("tizi", "mici"):
      with self.subTest(device=device):
        manifest, partitions = self._partitions(device)
        assert partitions == manifest

  def test_three_gets_its_own_abl_and_boot(self):
    manifest, partitions = self._partitions("tici")
    with real_open(TICI_MANIFEST) as f:
      tici = {p["name"]: p for p in json.load(f)}
    assert [p["name"] for p in partitions] == [p["name"] for p in manifest]
    for original, p in zip(manifest, partitions, strict=True):
      assert p == (tici[p["name"]] if p["name"] in ("abl", "boot") else original)

  def test_three_never_falls_back_to_the_3x_partitions(self):
    with tempfile.TemporaryDirectory() as d:
      for name, content in (("missing", None), ("empty", ""), ("broken", "[{"), ("no_boot", '[{"name": "abl"}]')):
        with self.subTest(name):
          path = os.path.join(d, name)
          if content is not None:
            with real_open(path, "w") as f:
              f.write(content)
          with self.assertRaises(RuntimeError):
            self._partitions("tici", path)
          # the other devices don't need the file
          manifest, partitions = self._partitions("tizi", path)
          assert partitions == manifest

  def test_nothing_is_touched_without_the_three_partitions(self):
    with mock.patch.object(agnos, "restore_partitions", side_effect=RuntimeError), \
         mock.patch.object(agnos.subprocess, "run") as run, mock.patch.object(agnos.subprocess, "check_output") as check_output, \
         mock.patch.object(agnos, "flash_partition") as flash, mock.patch.object(agnos, "clear_partition_hash") as clear:
      for func in (agnos.flash_agnos_update, agnos.swap):
        with self.assertRaises(RuntimeError):
          func(MANIFEST, 1, mock.Mock())
      for m in (run, check_output, flash, clear):
        m.assert_not_called()


if __name__ == "__main__":
  unittest.main()
