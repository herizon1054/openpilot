import re
import unittest

from opendbc.car.values import PLATFORMS

from dragonpilot.system.manager.vehicle_model_collector import QUALIFIERS, VehicleModelCollector, pack_selection, selection_name


class TestVehicleModelCollector(unittest.TestCase):
  def setUp(self):
    self.collector = VehicleModelCollector()

  def test_every_platform_can_be_selected(self):
    expected = {str(p) for p in PLATFORMS} - {"COMMA_BODY", "MOCK"}
    for language in ("en", "zh-CHT", "zh-CHS"):
      options = [o for group in self.collector.collect_options(language).values() for o in group]
      assert {platform for _, platform in options} == expected
      names = [name for name, _ in options]
      assert len(names) == len(set(names)), "names are the dialog's keys, they must be unique"

  def test_names(self):
    assert ["Toyota Corolla Cross Hybrid (Taiwan only) 2026", "TOYOTA_COROLLA_TSS2"] in self.collector.collect_options()["Toyota"]
    zh = self.collector.collect_options("zh-CHT")
    assert ["Toyota Corolla Cross Hybrid (台灣) 2026", "TOYOTA_COROLLA_TSS2"] in zh["Toyota"]
    assert ["Honda Fit (台灣) 2021", "HONDA_FIT_4G"] in zh["Honda"]
    assert ["Kia Niro EV (無 HDA II) 2023-25", "KIA_NIRO_EV_2ND_GEN"] in zh["Kia"]

  def test_no_untranslated_region(self):
    for language in QUALIFIERS:
      for options in self.collector.collect_options(language).values():
        for name, _ in options:
          assert not re.search(r"\bonly\b|\bwith", name, re.IGNORECASE), name

  def test_font_glyphs(self):
    # the UI fonts only load ASCII and the characters of the translations, anything else shows as "?"
    for language in ("en", *QUALIFIERS):
      known = {c for _, name in QUALIFIERS.get(language, ()) for c in name}
      for make, options in self.collector.collect_options(language).items():
        for text in (make, *(name for name, _ in options)):
          assert all(c.isascii() or c in known for c in text), text

  def test_selection_name(self):
    packed = pack_selection("HONDA_FIT_4G", "Honda Fit (台灣) 2021")
    assert selection_name("HONDA_FIT_4G", packed) == "Honda Fit (台灣) 2021"
    assert selection_name("HONDA_FIT", packed) == "HONDA_FIT"  # platform changed elsewhere
    assert selection_name("HONDA_FIT", None) == "HONDA_FIT"  # selected before names existed
    assert selection_name(None, packed) == ""
    assert selection_name("", packed) == ""


if __name__ == "__main__":
  unittest.main()
