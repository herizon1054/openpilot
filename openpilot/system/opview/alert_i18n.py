"""opview 共用模組：comma 警示文字（selfdriveState.alertText1 / alertText2）翻成 comma 目前的語言再送給 opview。

selfdrived 寫進 selfdriveState 的警示文字一律是英文（數字已經填進去），comma 自己的螢幕是在畫面上才翻譯
（selfdrive/ui/onroad/alert_renderer.py 的 tr_alert）。opview 收到的是原本的英文，所以在串流端用同一套翻譯：
  - 語言：Params "LanguageSetting"（去掉 main_ 前綴），和 comma 螢幕相同；每 [CHECK_EVERY_S] 秒重讀一次，改了就重新載入
  - 翻譯表：openpilot.system.ui.lib.multilang 的 Multilang（app_<語言>.po）
  - 比對：Multilang 有 tr_alert（dragonpilot 系）就用它；沒有（其他分支）就用這裡同樣規則的 [match_alert]：
    先找完全相同的字串，再用含 {} 的樣板比對、把抓到的值（也翻譯過）填回去
  - 英文、讀不到語言、載入失敗 → 原樣傳回（和以前完全一樣）
同一段文字只翻一次（快取 [CACHE_MAX] 筆，換語言清空）：tr_alert 找樣板要掃整份表，selfdriveState 一秒好幾筆，文字大多不變。

這個檔案不依賴 capnp / cereal，可以單獨測試（tests/test_opview_alert_i18n.py）。
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable

# Translator = 給一段英文，傳回翻譯（沒有翻譯就原樣）
Translator = Callable[[str], str]


def match_alert(text: str, translations: dict[str, str], tr: Translator | None = None) -> str:
  """和 dragonpilot multilang.tr_alert 相同的規則：完全相同優先，否則用含 {} 的樣板（長的先比）比對。"""
  if not text:
    return text
  exact = translations.get(text)
  if exact:
    return exact
  sub = tr or (lambda s: translations.get(s) or s)
  for msgid, msgstr in sorted(translations.items(), key=lambda kv: -len(kv[0])):
    if '{}' not in msgid or not msgstr:
      continue
    pattern = '^' + '(.*?)'.join(re.escape(part) for part in msgid.split('{}')) + '$'
    m = re.match(pattern, text)
    if m:
      result = msgstr
      for v in (sub(g) for g in m.groups()):
        result = result.replace('{}', v, 1)
      return result.replace('{}', '')
  return text


def _read_language(params) -> str:
  try:
    v = params.get("LanguageSetting")
  except Exception:
    return "en"
  if v is None:
    return "en"
  s = v.decode() if isinstance(v, bytes) else str(v)
  return s.removeprefix("main_") or "en"


def _multilang_translator(lang: str) -> Translator | None:
  """comma 螢幕同一份翻譯表（app_<lang>.po）；載入不到傳回 None（照英文送）。"""
  try:
    from openpilot.system.ui.lib.multilang import Multilang
  except Exception:
    return None
  try:
    ml = Multilang()
    if ml.language != lang:
      ml._language = lang
    ml.setup()
  except Exception:
    return None
  translations = getattr(ml, "_translations", None) or {}
  if not translations:
    return None
  if hasattr(ml, "tr_alert"):
    return ml.tr_alert
  return lambda text: match_alert(text, translations, ml.tr)


class OpviewAlertTranslator:
  CHECK_EVERY_S = 5.0
  CACHE_MAX = 512

  def __init__(self, params=None, params_factory: Callable[[], object] | None = None,
               factory: Callable[[str], Translator | None] = _multilang_translator, clock: Callable[[], float] = time.monotonic):
    # params_factory：stream.py 傳 lambda: Params()，讓測試 monkeypatch stream.Params 時這裡也跟著換
    self._params = params
    self._params_factory = params_factory
    self._factory = factory
    self._clock = clock
    self._lang: str | None = None
    self._tr: Translator | None = None
    self._checked = -1e9
    self._cache: dict[str, str] = {}

  @property
  def language(self) -> str | None:
    return self._lang

  def _params_obj(self):
    if self._params is None:
      try:
        if self._params_factory is not None:
          self._params = self._params_factory()
        else:
          from openpilot.common.params import Params
          self._params = Params()
      except Exception:
        return None
    return self._params

  def _refresh(self) -> None:
    now = self._clock()
    if now - self._checked < self.CHECK_EVERY_S:
      return
    self._checked = now
    p = self._params_obj()
    lang = "en" if p is None else _read_language(p)
    if lang == self._lang:
      return
    self._lang = lang
    self._cache.clear()
    self._tr = None if lang == "en" else self._factory(lang)

  def translate(self, text: str) -> str:
    if not text:
      return text
    self._refresh()
    tr = self._tr
    if tr is None:
      return text
    hit = self._cache.get(text)
    if hit is not None:
      return hit
    try:
      out = tr(text) or text
    except Exception:
      out = text
    if len(self._cache) >= self.CACHE_MAX:
      self._cache.clear()
    self._cache[text] = out
    return out

  def apply(self, msg_dict: dict) -> dict:
    """selfdriveState 精簡後的 dict：alertText1 / alertText2 換成翻譯（原地修改並傳回）"""
    for k in ("alertText1", "alertText2"):
      v = msg_dict.get(k)
      if isinstance(v, str) and v:
        msg_dict[k] = self.translate(v)
    return msg_dict
