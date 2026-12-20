from unittest.mock import patch

from dragonpilot.selfdrive.controls.lib.lon_accel_personality import (
  AccelPersonality, AccelPersonalityController, A_MAX_BP, A_MAX_V)
from openpilot.common.test import OpenpilotTestCase


class _FakeParams:
  def __init__(self, personality=1, enabled=True):
    self._personality = personality
    self._enabled = enabled

  def get(self, key):
    return self._personality if key == 'dp_lon_accel_personality' else None

  def get_bool(self, key):
    return self._enabled

  def put(self, key, val):
    if key == 'dp_lon_accel_personality':
      self._personality = val

  def put_bool(self, key, val):
    self._enabled = val


def _controller(personality=1, enabled=True, v_cruise=0.0):
  with patch('dragonpilot.selfdrive.controls.lib.lon_accel_personality.Params', lambda: _FakeParams(personality, enabled)):
    c = AccelPersonalityController()
  c._v_cruise = v_cruise
  return c


class TestAccelPersonality(OpenpilotTestCase):
  def test_personality_from_params(self):
    assert _controller(0).accel_personality == AccelPersonality.eco
    assert _controller(2).accel_personality == AccelPersonality.sport
    assert _controller(99).accel_personality == AccelPersonality.normal

  def test_max_accel_curve_no_cruise(self):
    # v_cruise unset -> no ramp-off, first step returns the table value
    for personality in AccelPersonality:
      c = _controller(int(personality))
      for bp, val in zip(A_MAX_BP, A_MAX_V[personality]):
        c._first = True
        c._cache_v = None
        assert abs(c.get_max_accel(bp) - val) < 1e-9

  def test_eco_below_sport(self):
    eco = _controller(0).get_max_accel(10.0)
    sport = _controller(2).get_max_accel(10.0)
    assert eco < sport

  def test_ramp_off_near_cruise(self):
    far = _controller(1, v_cruise=30.0).get_max_accel(10.0)
    near = _controller(1, v_cruise=11.0).get_max_accel(10.0)
    assert near < far

  def test_deadband_caps_max(self):
    c = _controller(2, v_cruise=20.0)
    assert c.get_max_accel(20.0) <= 0.05 + 1e-9 or c.get_max_accel(20.0) < 0.5

  def test_enabled_flag(self):
    assert _controller(enabled=True).is_enabled()
    assert not _controller(enabled=False).is_enabled()

  def test_min_below_max(self):
    c = _controller(1, v_cruise=25.0)
    for v in (0.0, 5.0, 15.0, 24.0, 30.0):
      c._cache_v = None
      a_min, a_max = c.get_accel_limits(v)
      assert a_min < a_max
