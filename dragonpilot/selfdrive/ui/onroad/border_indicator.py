"""
Copyright (c) 2026, Rick Lan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, and/or sublicense,
for non-commercial purposes only, subject to the following conditions:

- The above copyright notice and this permission notice shall be included in
  all copies or substantial portions of the Software.
- Commercial use (e.g. use in a product, service, or activity intended to
  generate revenue) is prohibited without explicit written permission from
  the copyright holder.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

dp - everything dragonpilot draws on the onroad border.

Draws directional blinker and blindspot side strips on the left/right edges.
eGPU (chestnut) status is shown by the HUD icon instead of corner Ls.
"""
import raylib_nb as rl  # dp - v1.0 UI uses raylib_nb, mixing pyray structs crashes draw calls

from openpilot.selfdrive.ui import UI_BORDER_SIZE
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app

# side strips - blinker / blindspot
INDICATOR_BLINK_RATE_FAST = int(gui_app.target_fps * 0.25)
INDICATOR_BLINK_RATE_STD = int(gui_app.target_fps * 0.5)
INDICATOR_COLOR_BSM = rl.Color(255, 255, 0, 255)
INDICATOR_COLOR_BLINKER = rl.Color(0, 255, 0, 255)

TRANSPARENT = rl.Color(0, 0, 0, 0)


def indicator_side_state(blinker_state, bsm_state, show_prev, count_prev):
  """Next (show, count, color) for one side strip. Pure, so it is testable."""
  show, count, color = show_prev, count_prev, TRANSPARENT

  if not blinker_state and not bsm_state:
    show = False
    count = 0
  else:
    count += 1

  if bsm_state and blinker_state:
    show = not show if count % INDICATOR_BLINK_RATE_FAST == 0 else show
    color = INDICATOR_COLOR_BSM
  elif blinker_state:
    show = not show if count % INDICATOR_BLINK_RATE_STD == 0 else show
    color = INDICATOR_COLOR_BLINKER
  elif bsm_state:
    show = True
    color = INDICATOR_COLOR_BSM
  else:
    show = False

  return show, count, color


class DpBorderIndicator:
  def __init__(self):
    self._show_left = False
    self._show_right = False
    self._count_left = 0
    self._count_right = 0
    self._color_left = TRANSPARENT
    self._color_right = TRANSPARENT

  def render(self, rect: rl.Rectangle):
    """Called once per frame, after the upstream border is drawn."""
    self._update(ui_state.sm)
    self._draw_side_strips(rect)

  # ---------- state ----------

  def _update(self, sm):
    cs = sm['carState']
    self._show_left, self._count_left, self._color_left = \
      indicator_side_state(cs.leftBlinker, cs.leftBlindspot, self._show_left, self._count_left)
    self._show_right, self._count_right, self._color_right = \
      indicator_side_state(cs.rightBlinker, cs.rightBlindspot, self._show_right, self._count_right)

  # ---------- drawing ----------

  def _draw_side_strips(self, rect: rl.Rectangle):
    y = int(rect.y + 4 * UI_BORDER_SIZE)
    height = int(rect.height - 8 * UI_BORDER_SIZE)
    if self._show_left:
      rl.draw_rectangle(int(rect.x), y, UI_BORDER_SIZE, height, self._color_left)
    if self._show_right:
      rl.draw_rectangle(int(rect.x + rect.width - UI_BORDER_SIZE), y, UI_BORDER_SIZE, height, self._color_right)
