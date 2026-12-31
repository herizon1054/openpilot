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

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Honda modified-EPS support: the torque request curve and the gains that go with it.
"""
import numpy as np

from opendbc.car.honda.values import CAR, HondaFlags

# Positive half of the request curve, (breakpoints, values): normalised torque * breakpoints[-1] -> CAN torque.
# The modified firmware keeps the stock map up to 2560 and stretches the top of it.
#
# HONDA_CIVIC
#   stock request input values:     0x0000, 0x00DE, 0x014D, 0x01EF, 0x0290, 0x0377, 0x0454, 0x0610, 0x06EE
#   stock request output values:    0x0000, 0x0917, 0x0DC5, 0x1017, 0x119F, 0x140B, 0x1680, 0x1680, 0x1680
#   modified request output values: 0x0000, 0x0917, 0x0DC5, 0x1017, 0x119F, 0x140B, 0x1680, 0x2880, 0x3180
#   stock filter output values:     0x009F, 0x0108, 0x0108, 0x0108, 0x0108, 0x0108, 0x0108, 0x0108, 0x0108
#   modified filter output values:  0x009F, 0x0108, 0x0108, 0x0108, 0x0108, 0x0108, 0x0108, 0x0400, 0x0480
#   note: max request allowed is 4096, but request is capped at 3840 in firmware, so modifications result in 2x max
# HONDA_CRV_5G
#   stock request input values:     0x0000, 0x00DB, 0x01BB, 0x0296, 0x0377, 0x0454, 0x0532, 0x0610, 0x067F
#   stock request output values:    0x0000, 0x0500, 0x0A15, 0x0E6D, 0x1100, 0x1200, 0x129A, 0x134D, 0x1400
#   modified request output values: 0x0000, 0x0500, 0x0A15, 0x0E6D, 0x1100, 0x1200, 0x1ACD, 0x239A, 0x2800
EPS_MOD_LOOKUP = {
  CAR.HONDA_CIVIC: ([0, 2560, 8000], [0, 2560, 3840]),
  CAR.HONDA_CRV_5G: ([0, 2560, 10000], [0, 2560, 3840]),
  # acm - not in dragonpilot/dev: from sunnypilot (MIT License), as carried by mvl-boston/opendbc sp-honda-202612 (c906525)
  CAR.HONDA_CIVIC_BOSCH: ([0, 2564, 8000], [0, 2564, 3840]),
  CAR.HONDA_CIVIC_BOSCH_DIESEL: ([0, 2564, 8000], [0, 2564, 3840]),
  CAR.HONDA_CIVIC_2022: ([0, 2564, 8000], [0, 2564, 3840]),
}

# kpV, kiV. The Accord keeps its stock request curve and only changes gains.
EPS_MOD_PID = {
  CAR.HONDA_CIVIC: ([0.3], [0.1]),
  CAR.HONDA_ACCORD: ([0.3], [0.09]),
  CAR.HONDA_CRV_5G: ([0.21], [0.07]),
  # acm - same source as the curves above, for the 2.5x modified EPS
  CAR.HONDA_CIVIC_BOSCH: ([0.3], [0.09]),
  CAR.HONDA_CIVIC_BOSCH_DIESEL: ([0.3], [0.09]),
  CAR.HONDA_CIVIC_2022: ([0.3], [0.09]),
}


def get_eps_mod_lookup(CP):
  if not CP.flags & HondaFlags.EPS_MODIFIED:
    return None
  return EPS_MOD_LOOKUP.get(CP.carFingerprint)


def eps_mod_torque(lookup, torque):
  # torque is normalised and already in CAN sign; anything past +/-1 saturates at the top of the curve
  bp, v = lookup
  return int(np.sign(torque) * np.interp(abs(torque) * bp[-1], bp, v))
