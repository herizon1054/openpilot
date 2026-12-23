import re

import raylib_nb as rl
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.lib.application import font_fallback


def _break_long_word(font: rl.Font, word: str, font_size: int, max_width: float, spacing: float = 0) -> list[str]:
  if not word:
    return []

  parts = []
  remaining = word

  while remaining:
    if measure_text_cached(font, remaining, font_size, spacing).x <= max_width:
      parts.append(remaining)
      break

    # Binary search for the longest substring that fits
    left, right = 1, len(remaining)
    best_fit = 1

    while left <= right:
      mid = (left + right) // 2
      substring = remaining[:mid]
      width = measure_text_cached(font, substring, font_size, spacing).x

      if width <= max_width:
        best_fit = mid
        left = mid + 1
      else:
        right = mid - 1

    # Add the part that fits
    parts.append(remaining[:best_fit])
    remaining = remaining[best_fit:]

  return parts


# dp - Chinese / Japanese text has no spaces, so it can break between any two characters
_CJK = "\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
_CJK_RE = re.compile(f"[{_CJK}]")
_CJK_UNIT_RE = re.compile(f"[{_CJK}]|[^{_CJK}]+")
_NO_LINE_START = set("，。、；：！？）」』】》〉…—％,.;:!?)]}%")
_NO_LINE_END = set("（「『【《〈([{")


def _cjk_units(paragraph: str) -> list[str]:
  """Split into pieces that must stay on one line; a leading space marks a space before the piece."""
  units: list[str] = []
  for word in paragraph.split():
    for i, piece in enumerate(_CJK_UNIT_RE.findall(word)):
      spaced = i == 0 and bool(units)
      prev = units[-1] if units else ""
      glue = not spaced and prev and (piece[0] in _NO_LINE_START or prev[-1] in _NO_LINE_END)
      number_unit = spaced and prev.strip().isdigit() and not _CJK_RE.match(piece)  # "50 km/h"
      if glue or number_unit:
        units[-1] += (" " if spaced else "") + piece
      else:
        units.append((" " if spaced else "") + piece)
  return units


def _wrap_cjk(font: rl.Font, paragraph: str, font_size: int, max_width: float, spacing: float) -> list[str]:
  lines: list[str] = []
  units = _cjk_units(paragraph)
  start = 0
  while start < len(units):
    # Binary search for the most units that fit on this line
    left, right, fit = 1, len(units) - start, 0
    while left <= right:
      mid = (left + right) // 2
      if measure_text_cached(font, "".join(units[start:start + mid]).strip(), font_size, spacing).x <= max_width:
        fit, left = mid, mid + 1
      else:
        right = mid - 1

    if fit:
      lines.append("".join(units[start:start + fit]).strip())
      start += fit
    else:
      # A single piece is wider than the line (e.g. a URL): the rest of it keeps filling the next line
      head, *rest = _break_long_word(font, units[start].strip(), font_size, max_width, spacing)
      lines.append(head)
      units[start] = "".join(rest)
      start += not rest
  return lines


_cache: dict[int, list[str]] = {}


def wrap_text(font: rl.Font, text: str, font_size: int, max_width: float, spacing: float = 0) -> list[str]:
  font = font_fallback(font)
  spacing = round(spacing, 4)
  key = hash((font.texture.id, text, font_size, max_width, spacing))
  if key in _cache:
    return _cache[key]

  if not text or max_width <= 0:
    return []

  # Split text by newlines first to preserve explicit line breaks
  paragraphs = text.split('\n')
  all_lines: list[str] = []

  for paragraph in paragraphs:
    # Handle empty paragraphs (preserve empty lines)
    if not paragraph.strip():
      all_lines.append("")
      continue

    if _CJK_RE.search(paragraph):
      all_lines.extend(_wrap_cjk(font, paragraph, font_size, max_width, spacing))
      continue

    # Process each paragraph separately
    words = paragraph.split()
    if not words:
      all_lines.append("")
      continue

    lines: list[str] = []
    current_line: list[str] = []

    for word in words:
      word_width = measure_text_cached(font, word, font_size, spacing).x

      # Check if word alone exceeds max width (need to break the word)
      if word_width > max_width:
        # Finish current line if it has content
        if current_line:
          lines.append(" ".join(current_line))
          current_line = []

        # Break the long word into parts
        lines.extend(_break_long_word(font, word, font_size, max_width, spacing))
        continue

      # Measure the actual joined string to get accurate width (accounts for kerning, etc.)
      test_line = " ".join(current_line + [word]) if current_line else word
      test_width = measure_text_cached(font, test_line, font_size, spacing).x

      # Check if word fits on current line
      if test_width <= max_width:
        current_line.append(word)
      else:
        # Start new line with this word
        if current_line:
          lines.append(" ".join(current_line))
        current_line = [word]

    # Add remaining words
    if current_line:
      lines.append(" ".join(current_line))

    # Add all lines from this paragraph
    all_lines.extend(lines)

  _cache[key] = all_lines
  return all_lines
