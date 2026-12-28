import builtins
import io
import json
import os
import unittest
from unittest import mock

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware.comma import agnos

MANIFEST = os.path.join(BASEDIR, "openpilot/common/hardware/comma/agnos.json")
TICI_MANIFEST = os.path.join(BASEDIR, "dragonpilot/system/hardware/agnos_tici.json")
real_open = builtins.open


class TestAgnosPartitions(unittest.TestCase):
  def _partitions(self, device):
    def fake_open(path, *args, **kwargs):
      if path == "/sys/firmware/devicetree/base/model":
        return io.StringIO(f"comma {device}\x00")
      if path == "/data/openpilot/dragonpilot/system/hardware/agnos_tici.json":
        path = TICI_MANIFEST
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


if __name__ == "__main__":
  unittest.main()
