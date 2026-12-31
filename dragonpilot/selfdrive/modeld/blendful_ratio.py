"""
dp - LCA: Blendful strength ratio (dp_lat_blendful_ratio).

Not in sunnypilot (intentional dp1.0_crazy addition). blendful.py stays a verbatim sunnypilot port;
this only scales the curvature nudge Blendful.update() returns before modeld adds it to the
model's desired curvature:

  desired_curvature += ratio * blendful(desired_curvature)

Blendful's own state (trust, fit, build/release rate limits) is untouched, so 70% gives exactly
70% of the nudge Blendful would have added at 100%, with the same timing.

- Param is an INT percent: 50..100 in steps of 10, default 100. Anything else is clamped and
  snapped to the nearest step (a corrupt value falls back to 100).
- At 100% wrap() returns the Blendful function object itself, so modeld calls exactly the same
  code as before this setting existed (bit-identical output).
- A change while driving ramps at RAMP_PER_SEC instead of stepping, so a tap on the setting
  never makes the steering jump.
"""
from collections.abc import Callable

from openpilot.common.realtime import DT_MDL

PARAM_KEY = "dp_lat_blendful_ratio"
RATIO_DEFAULT = 100  # %
RATIO_MIN = 50  # %
RATIO_MAX = 100  # %
RATIO_STEP = 10  # %
RAMP_PER_SEC = 0.25  # ratio units / s: 100% -> 50% over 2 s


def parse_ratio(raw) -> float:
  """Param value (int, str, bytes or None) -> ratio in [0.5, 1.0], snapped to 10% steps."""
  try:
    if isinstance(raw, bytes):
      raw = raw.decode()
    pct = int(float(raw))
  except (TypeError, ValueError):
    pct = RATIO_DEFAULT
  pct = min(max(pct, RATIO_MIN), RATIO_MAX)
  pct = int(round(pct / RATIO_STEP)) * RATIO_STEP
  return pct / 100.0


class BlendfulRatio:
  def __init__(self, raw=RATIO_DEFAULT):
    self.target = parse_ratio(raw)
    self.applied = self.target  # no ramp at start: modeld starts with the saved value

  def set_target(self, raw) -> None:
    self.target = parse_ratio(raw)

  def update(self) -> float:
    """Call once per model frame (DT_MDL). Moves the applied ratio toward the target."""
    if self.applied != self.target:
      step = RAMP_PER_SEC * DT_MDL
      if abs(self.target - self.applied) <= step:
        self.applied = self.target  # land exactly on the step value (1.0 stays exactly 1.0)
      elif self.target > self.applied:
        self.applied += step
      else:
        self.applied -= step
    return self.applied

  def wrap(self, fn: Callable[[float], float] | None) -> Callable[[float], float] | None:
    """Scale the Blendful nudge. At exactly 100% the original function is returned unchanged."""
    if fn is None or self.applied == 1.0:
      return fn
    ratio = self.applied
    return lambda desired_curvature: ratio * fn(desired_curvature)
