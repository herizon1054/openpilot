import unittest
from types import SimpleNamespace
from unittest import mock

import raylib_nb as rl

from openpilot.selfdrive.ui import UI_BORDER_SIZE
from dragonpilot.selfdrive.ui.onroad import border_indicator as bo
from dragonpilot.selfdrive.ui.onroad.border_indicator import (
  DpBorderIndicator, indicator_side_state,
  INDICATOR_BLINK_RATE_FAST, INDICATOR_BLINK_RATE_STD,
  INDICATOR_COLOR_BSM, INDICATOR_COLOR_BLINKER, TRANSPARENT,
)

W, H = 2160, 1080


def rgba(c):
  return (c.r, c.g, c.b, c.a)


class FakeSm:
  """Minimal SubMaster stand-in. __getitem__ must live on the type, not the instance."""
  def __init__(self, data):
    self._data = data

  def __getitem__(self, k):
    return self._data[k]


def fake_sm(left_blinker=False, right_blinker=False, left_bsm=False, right_bsm=False):
  cs = SimpleNamespace(leftBlinker=left_blinker, rightBlinker=right_blinker,
                       leftBlindspot=left_bsm, rightBlindspot=right_bsm)
  return FakeSm({'carState': cs})


# --------------------------------------------------------------------------
# side strips (pure)
# --------------------------------------------------------------------------
class TestIndicatorSideState(unittest.TestCase):
  def test_idle_clears_and_resets_count(self):
    show, count, color = indicator_side_state(False, False, True, 7)
    self.assertFalse(show)
    self.assertEqual(count, 0)
    self.assertEqual(rgba(color), rgba(TRANSPARENT))

  def test_bsm_alone_is_solid(self):
    show, count, color = indicator_side_state(False, True, False, 0)
    self.assertTrue(show)
    self.assertEqual(rgba(color), rgba(INDICATOR_COLOR_BSM))
    for _ in range(INDICATOR_BLINK_RATE_FAST * 3):
      show, count, _ = indicator_side_state(False, True, show, count)
      self.assertTrue(show)

  def test_blinker_toggles_at_standard_rate(self):
    show, _, color = indicator_side_state(True, False, False, INDICATOR_BLINK_RATE_STD - 1)
    self.assertTrue(show)
    self.assertEqual(rgba(color), rgba(INDICATOR_COLOR_BLINKER))

  def test_blinker_holds_between_toggles(self):
    show, _, _ = indicator_side_state(True, False, False, 0)
    self.assertFalse(show)

  def test_bsm_plus_blinker_blinks_fast_and_is_yellow(self):
    show, _, color = indicator_side_state(True, True, False, INDICATOR_BLINK_RATE_FAST - 1)
    self.assertTrue(show)
    self.assertEqual(rgba(color), rgba(INDICATOR_COLOR_BSM))

  def test_count_accumulates_while_active(self):
    count = 0
    for i in range(1, 6):
      _, count, _ = indicator_side_state(True, False, False, count)
      self.assertEqual(count, i)


# --------------------------------------------------------------------------
# drawing: side strips only (no corner Ls)
# --------------------------------------------------------------------------
class TestDrawing(unittest.TestCase):
  def _capture(self, fn):
    calls = []
    with mock.patch.object(bo.rl, 'draw_rectangle', side_effect=lambda x, y, w, h, c: calls.append((x, y, w, h, c))):
      fn()
    return calls

  def test_render_draws_nothing_when_idle(self):
    o = DpBorderIndicator()
    with mock.patch.object(bo, 'ui_state', SimpleNamespace(sm=fake_sm())):
      calls = self._capture(lambda: o.render(rl.Rectangle(0, 0, W, H)))
    self.assertEqual(calls, [])

  def test_render_draws_left_strip_only(self):
    o = DpBorderIndicator()
    with mock.patch.object(bo, 'ui_state', SimpleNamespace(sm=fake_sm(left_bsm=True))):
      calls = self._capture(lambda: o.render(rl.Rectangle(0, 0, W, H)))
    self.assertEqual(len(calls), 1)
    x, y, w, h, color = calls[0]
    self.assertEqual((x, y, w, h), (0, 4 * UI_BORDER_SIZE, UI_BORDER_SIZE, H - 8 * UI_BORDER_SIZE))
    self.assertEqual(rgba(color), rgba(INDICATOR_COLOR_BSM))

  def test_render_draws_both_side_strips_without_corners(self):
    o = DpBorderIndicator()
    with mock.patch.object(bo, 'ui_state', SimpleNamespace(sm=fake_sm(left_bsm=True, right_bsm=True))):
      calls = self._capture(lambda: o.render(rl.Rectangle(0, 0, W, H)))
    self.assertEqual(len(calls), 2)
    self.assertEqual(calls[0][0], 0)
    self.assertEqual(calls[1][0], W - UI_BORDER_SIZE)


if __name__ == "__main__":
  unittest.main()
