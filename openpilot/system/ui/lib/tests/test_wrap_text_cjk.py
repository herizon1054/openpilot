import pytest

from openpilot.system.ui.lib import wrap_text as wt


class _Font:
  class texture:
    id = 1


@pytest.fixture(autouse=True)
def fake_metrics(monkeypatch):
  # CJK characters are twice as wide as latin ones
  class Size:
    def __init__(self, x):
      self.x = x

  monkeypatch.setattr(wt, "font_fallback", lambda f: f)
  monkeypatch.setattr(wt, "measure_text_cached", lambda f, t, s, sp=0: Size(sum(2 if wt._CJK_RE.match(c) else 1 for c in t)))
  wt._cache.clear()


def wrap(text, width):
  return wt.wrap_text(_Font, text, 40, width)


def test_mixed_text_leaves_no_short_leftover_lines():
  text = "開啟後會把模型規劃的停止點變成固定的虛擬停止線交給 MPC，讓紅綠燈停等更穩定，由 e2e 自行停車。車速 50 km/h 以上且 opview 有連線時才介入。"
  lines = wrap(text, 40)
  assert "".join(lines).replace(" ", "") == text.replace(" ", "")
  assert all(sum(2 if wt._CJK_RE.match(c) else 1 for c in ln) <= 40 for ln in lines)
  assert all(sum(2 if wt._CJK_RE.match(c) else 1 for c in ln) >= 30 for ln in lines[:-1])


@pytest.mark.parametrize("width", range(12, 60))
def test_words_and_punctuation_stay_together(width):
  lines = wrap("停不停車由駕駛模型（e2e）決定；關閉時，由 opview 判斷。車速 50 km/h 以上「介入」。", width)
  joined = "\n".join(lines)
  for word in ("（e2e）", "opview", "50 km/h", "「介"):
    assert word in joined
  assert all(ln[0] not in wt._NO_LINE_START and ln[-1] not in wt._NO_LINE_END for ln in lines)


def test_long_url_still_breaks():
  lines = wrap("請到 https://connect.comma.ai/abcdefghijklmnop 查看", 20)
  assert "".join(lines).replace(" ", "") == "請到https://connect.comma.ai/abcdefghijklmnop查看"
  assert all(len(ln) <= 20 for ln in lines)


def test_latin_text_is_unchanged():
  assert wrap("the quick brown fox jumps over", 12) == ["the quick", "brown fox", "jumps over"]
  assert wrap("a\n\nb", 12) == ["a", "", "b"]
