"""opview 警示文字翻譯（alert_i18n.py）：不依賴 capnp / cereal，任何分支都能跑。"""
import unittest

from openpilot.system.opview.alert_i18n import OpviewAlertTranslator, _read_language, match_alert

ZH = {
  "Pedal Pressed": "踏板已踩下",
  "Auto Brake Hold Active": "自動煞車維持中",
  "Steer Assist Unavailable Below {}": "{} 以下無法輔助轉向",
  "{} minute{} Left": "剩下 {} 分鐘",
  "Driving Personality: {}": "駕駛風格：{}",
  "Relaxed": "舒適",
}


class FakeParams:
  def __init__(self, lang=None, raise_=False):
    self.lang, self.raise_, self.reads = lang, raise_, 0

  def get(self, key):
    assert key == "LanguageSetting"
    self.reads += 1
    if self.raise_:
      raise KeyError(key)
    return self.lang


class Clock:
  def __init__(self):
    self.t = 0.0

  def __call__(self):
    return self.t


def _translator(lang, factory_calls=None, clock=None):
  calls = factory_calls if factory_calls is not None else []

  def factory(code):
    calls.append(code)
    return lambda s: match_alert(s, ZH) if code == "zh-CHT" else s
  return OpviewAlertTranslator(params=FakeParams(lang), factory=factory, clock=clock or Clock()), calls


class TestOpviewAlertI18n(unittest.TestCase):
  # plain unittest: openpilot 1.0 has no pytest
  def test_match_alert_exact_and_template(self):
    assert match_alert("Pedal Pressed", ZH) == "踏板已踩下"
    assert match_alert("Steer Assist Unavailable Below 30 km/h", ZH) == "30 km/h 以下無法輔助轉向"
    assert match_alert("Driving Personality: Relaxed", ZH) == "駕駛風格：舒適"   # 抓到的值也翻
    assert match_alert("5 minutes Left", ZH) == "剩下 5 分鐘"     # msgstr 的 {} 比 msgid 少：多的值丟掉
    assert match_alert("Something New", ZH) == "Something New"    # 沒有翻譯：原樣
    assert match_alert("", ZH) == ""


  def test_read_language(self):
    for raw, expected in [(b"main_zh-CHT", "zh-CHT"), ("main_en", "en"), ("zh-CHS", "zh-CHS"), (None, "en"), ("", "en")]:
      with self.subTest(raw=raw):
        assert _read_language(FakeParams(raw)) == expected


  def test_read_language_missing_param(self):
    assert _read_language(FakeParams(raise_=True)) == "en"   # 分支沒有這個參數：當英文


  def test_english_unchanged_and_no_catalog_loaded(self):
    tr, calls = _translator("main_en")
    d = {"alertText1": "Pedal Pressed", "alertText2": "", "enabled": True}
    assert tr.apply(d) == {"alertText1": "Pedal Pressed", "alertText2": "", "enabled": True}
    assert calls == []   # 英文不載入翻譯表


  def test_translate_zh_and_cache(self):
    tr, calls = _translator("main_zh-CHT")
    d = tr.apply({"alertText1": "Auto Brake Hold Active", "alertText2": "Steer Assist Unavailable Below 30 km/h"})
    assert d == {"alertText1": "自動煞車維持中", "alertText2": "30 km/h 以下無法輔助轉向"}
    assert tr.translate("Pedal Pressed") == "踏板已踩下"
    assert calls == ["zh-CHT"]
    assert tr._cache["Pedal Pressed"] == "踏板已踩下"


  def test_language_change_reloads_after_interval(self):
    clock = Clock()
    tr, calls = _translator("main_zh-CHT", clock=clock)
    assert tr.translate("Pedal Pressed") == "踏板已踩下"
    tr._params.lang = "main_en"
    clock.t = OpviewAlertTranslator.CHECK_EVERY_S - 0.1
    assert tr.translate("Pedal Pressed") == "踏板已踩下"            # 還沒到重讀時間
    clock.t = OpviewAlertTranslator.CHECK_EVERY_S + 0.1
    assert tr.translate("Pedal Pressed") == "Pedal Pressed"          # 改成英文
    assert tr._cache == {}
    tr._params.lang = "main_zh-CHT"
    clock.t = 2 * OpviewAlertTranslator.CHECK_EVERY_S + 0.2
    assert tr.translate("Pedal Pressed") == "踏板已踩下"
    assert calls == ["zh-CHT", "zh-CHT"]


  def test_catalog_load_failure_and_translator_error_fall_back_to_english(self):
    tr = OpviewAlertTranslator(params=FakeParams("main_zh-CHT"), factory=lambda code: None, clock=Clock())
    assert tr.translate("Pedal Pressed") == "Pedal Pressed"

    def boom(_):
      raise ValueError("bad")
    tr2 = OpviewAlertTranslator(params=FakeParams("main_zh-CHT"), factory=lambda code: boom, clock=Clock())
    assert tr2.translate("Pedal Pressed") == "Pedal Pressed"


  def test_params_factory_failure_is_english(self):
    def bad():
      raise RuntimeError("no params")
    tr = OpviewAlertTranslator(params_factory=bad, factory=lambda code: (lambda s: "X"), clock=Clock())
    assert tr.translate("Pedal Pressed") == "Pedal Pressed"


  def test_real_catalog_zh_cht(self):
    """分支內的真正翻譯表（app_zh-CHT.po）：和 comma 螢幕 tr_alert 同一份"""
    try:
      import openpilot.system.ui.lib.multilang as multilang
    except Exception as e:  # 沒有 UI 套件 / Params 的環境
      self.skipTest(f"multilang 無法載入：{e}")
    from openpilot.system.opview.alert_i18n import _multilang_translator
    tr = _multilang_translator("zh-CHT")
    if tr is None:
      self.skipTest("沒有 app_zh-CHT.po")
    assert tr("TAKE CONTROL IMMEDIATELY") != "TAKE CONTROL IMMEDIATELY"
    assert tr("Auto Brake Hold Active") == "自動煞車維持中"
    assert multilang is not None


if __name__ == "__main__":
  unittest.main()
