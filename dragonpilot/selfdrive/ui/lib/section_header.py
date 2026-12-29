"""dp - section headers for the dp settings panel (tici / tizi).

Sections used to be plain list rows ("### Lateral ###") in the same font as the settings
under them. Each section now gets a tinted band with its own color, icon, translated title
and a one-line summary.
"""
from collections.abc import Callable
from typing import NamedTuple

import raylib_nb as rl

from dragonpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

HEADER_HEIGHT = 154  # band = 154 - 30 - 10 = 114
BAND_MARGIN_TOP = 30
BAND_MARGIN_BOTTOM = 10
BAND_ALPHA = 60
EDGE_WIDTH = 14
ICON_CENTER_X = 90
TEXT_X = 165
TITLE_FONT_SIZE = 60
SUBTITLE_FONT_SIZE = 38
SUBTITLE_GAP = 35
SUBTITLE_COLOR = rl.Color(200, 200, 200, 255)


class SectionStyle(NamedTuple):
  color: rl.Color
  icon: str | None = None                        # "horizontal" | "vertical" | None (dot)
  title: Callable[[], str] | None = None         # None: show the section name as is (brands)
  subtitle: Callable[[], str] | None = None


SECTION_STYLES: dict[str, SectionStyle] = {
  "Lateral": SectionStyle(rl.Color(70, 155, 255, 255), "horizontal",
                          lambda: tr("Lateral"), lambda: tr("Steering and lane control")),
  "Longitudinal": SectionStyle(rl.Color(255, 150, 40, 255), "vertical",
                               lambda: tr("Longitudinal"), lambda: tr("Gas, brake and following distance")),
  # OSM page (its own entry in the settings sidebar)
  "OSM": SectionStyle(rl.Color(255, 150, 40, 255), "vertical", lambda: tr("OSM Dynamic Switch")),
  "OSM Map": SectionStyle(rl.Color(110, 200, 90, 255), None, lambda: tr("OSM Map"), lambda: tr("Offline map data for Dynamic E2E")),
  "UI": SectionStyle(rl.Color(180, 130, 255, 255), None, lambda: tr("UI"), lambda: tr("On-screen display")),
  "Device": SectionStyle(rl.Color(60, 200, 170, 255), None, lambda: tr("Device"), lambda: tr("Device and system")),
}
# car brands and anything a feature adds later
DEFAULT_STYLE = SectionStyle(rl.Color(170, 170, 170, 255))


def section_style(section: str) -> SectionStyle:
  return SECTION_STYLES.get(section, DEFAULT_STYLE)


def _draw_icon(icon: str | None, cx: float, cy: float, color: rl.Color) -> None:
  if icon is None:
    rl.draw_circle(int(cx), int(cy), 14, color)
    return

  # double-headed arrow: left-right for steering, up-down for gas/brake
  half, head, thick = 33, 16, 8
  def p(along: float, across: float) -> rl.Vector2:
    return rl.Vector2(cx + along, cy + across) if icon == "horizontal" else rl.Vector2(cx + across, cy + along)

  rl.draw_line_ex(p(-half, 0), p(half, 0), thick, color)
  for end in (-1, 1):
    tip = p(end * half, 0)
    for side in (-1, 1):
      rl.draw_line_ex(tip, p(end * (half - head), side * head), thick, color)
    rl.draw_circle(int(tip.x), int(tip.y), thick / 2, color)


class SectionHeader(Widget):
  def __init__(self, section: str):
    super().__init__()
    self._section = section
    self._style = section_style(section)
    self._font_title = gui_app.font(FontWeight.BOLD)
    self._font_subtitle = gui_app.font(FontWeight.NORMAL)
    self.set_rect(rl.Rectangle(0, 0, 0, HEADER_HEIGHT))

  def set_subtitle(self, subtitle: Callable[[], str]) -> None:
    self._style = self._style._replace(subtitle=subtitle)

  @property
  def title(self) -> str:
    return self._style.title() if self._style.title else self._section

  def set_parent_rect(self, parent_rect: rl.Rectangle) -> None:
    super().set_parent_rect(parent_rect)
    self._rect.width = parent_rect.width

  def _render(self, _):
    parent = self._parent_rect
    if parent is not None and (self._rect.y + self._rect.height <= parent.y or self._rect.y >= parent.y + parent.height):
      return

    color = self._style.color
    x, y = self._rect.x, self._rect.y + BAND_MARGIN_TOP
    h = self._rect.height - BAND_MARGIN_TOP - BAND_MARGIN_BOTTOM
    rl.draw_rectangle_rec(rl.Rectangle(x, y, self._rect.width, h), rl.Color(color.r, color.g, color.b, BAND_ALPHA))
    rl.draw_rectangle_rec(rl.Rectangle(x, y, EDGE_WIDTH, h), color)

    cy = y + h / 2
    _draw_icon(self._style.icon, x + ICON_CENTER_X, cy, color)

    title = self.title
    size = measure_text_cached(self._font_title, title, TITLE_FONT_SIZE)
    rl.draw_text_ex(self._font_title, title, rl.Vector2(x + TEXT_X, cy - size.y / 2), TITLE_FONT_SIZE, 0, rl.WHITE)

    if self._style.subtitle:
      subtitle = self._style.subtitle()
      sub_size = measure_text_cached(self._font_subtitle, subtitle, SUBTITLE_FONT_SIZE)
      sub_x = x + TEXT_X + size.x + SUBTITLE_GAP
      if sub_x + sub_size.x <= x + self._rect.width:
        rl.draw_text_ex(self._font_subtitle, subtitle, rl.Vector2(sub_x, cy - sub_size.y / 2), SUBTITLE_FONT_SIZE, 0, SUBTITLE_COLOR)
