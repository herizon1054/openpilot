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

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from openpilot.cereal import log

# Departure threshold: aggressive only while departing below 5 km/h
APM_DEPARTURE_SPEED = 5 * 1000 / 3600

# Standstill threshold: arm departure state only from a full stop
V_EGO_STANDSTILL = 0.01


class APM:
  """Adaptive Personality Mode (dplcc departure-only version).

  Armed at a full stop; while departing below 5 km/h the personality is
  forced to aggressive for a brisk start. Otherwise the user's selected
  personality is returned unchanged. Enable gate is the planner's
  DP_LON["dp_lon_apm"] (needs_restart), so APM does not read params.
  """

  def __init__(self):
    self.is_departing = False

  def get_personality(self, v_ego, personality):
    if v_ego < V_EGO_STANDSTILL:
      self.is_departing = True
    elif v_ego >= APM_DEPARTURE_SPEED:
      self.is_departing = False

    if self.is_departing and v_ego < APM_DEPARTURE_SPEED:
      return log.LongitudinalPersonality.aggressive
    return personality
