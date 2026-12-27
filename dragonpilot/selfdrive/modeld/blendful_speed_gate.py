"""
dp - LCA: Blendful speed gate (not in sunnypilot, intentional addition).

blendful.py stays a verbatim sunnypilot port, which works above MIN_SPEED = 5 m/s (18 km/h). This gate feeds its
`active` input instead: on at ON_KPH and above, off at OFF_KPH and below, and in between the last state is kept so
it does not flap around one speed. While inactive Blendful fades its own nudge out (0.5 m/s^3), so the steering
does not step when the gate closes. Speed is carState.vEgo (real speed, a little below most speedometers).
"""
KPH_TO_MS = 1 / 3.6
ON_KPH = 50.0
OFF_KPH = 40.0


class BlendfulSpeedGate:
  def __init__(self):
    self.open = False

  def update(self, v_ego: float) -> bool:
    if v_ego >= ON_KPH * KPH_TO_MS:
      self.open = True
    elif v_ego <= OFF_KPH * KPH_TO_MS:
      self.open = False
    return self.open
