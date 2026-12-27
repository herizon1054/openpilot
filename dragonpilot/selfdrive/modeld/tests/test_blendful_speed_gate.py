from pathlib import Path

import numpy as np

from dragonpilot.selfdrive.modeld.blendful import Blendful
from dragonpilot.selfdrive.modeld.blendful_speed_gate import BlendfulSpeedGate

X = 192.0 * (np.arange(33) / 32) ** 2


def model_output(offset):
  lines = np.zeros((1, 4, 33, 2))
  for i, y in enumerate((-5.4, -1.8, 1.8, 5.4)):
    lines[0, i, :, 0] = y + offset
  plan = np.zeros((1, 33, 15))
  plan[0, :, 0] = X
  return {'lane_lines': lines, 'lane_lines_stds': np.full((1, 4, 33, 2), 0.1),
          'lane_lines_prob': np.full((1, 8), 0.9), 'plan': plan}


def test_hysteresis():
  g = BlendfulSpeedGate()
  seq = [(0, False), (30, False), (45, False), (49.9, False), (50, True), (80, True), (45, True), (40.1, True),
         (40, False), (45, False), (49.9, False), (51, True), (20, False)]
  for kph, expected in seq:
    assert g.update(kph / 3.6) is expected, kph


def test_real_blendful_fades_without_step():
  g, b = BlendfulSpeedGate(), Blendful()
  out = []
  kphs = [45.0] * 100 + [55.0] * 200 + list(np.linspace(55, 35, 200)) + [35.0] * 100
  for kph in kphs:
    v = kph / 3.6
    out.append(b.update(model_output(0.6), v, g.update(v), 0.0, enabled=True) * v ** 2)
  out = np.array(out)
  assert np.all(out[:100] == 0.0)          # 45 km/h from below: still off
  assert out[299] > 0.1                    # on above 50
  first_off = next(i for i, k in enumerate(kphs) if i > 300 and k <= 40)
  assert out[first_off - 1] > 0.05         # still on between 40 and 50 when slowing down
  assert abs(out[-1]) < 1e-3               # faded out below 40
  assert np.abs(np.diff(out)).max() < 0.05  # no step in lateral accel per model frame


def test_modeld_wiring():
  src = (Path(__file__).parents[4] / 'openpilot/selfdrive/modeld/modeld.py').read_text(encoding='utf8')
  assert 'blendful_gate = BlendfulSpeedGate()' in src
  assert 'blendful_speed_ok = blendful_gate.update(v_ego)' in src
  assert 'blendful_active = blendful_speed_ok and desire == log.Desire.none' in src
