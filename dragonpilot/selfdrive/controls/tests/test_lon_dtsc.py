from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dragonpilot.selfdrive.controls.lib.lon_dtsc import DTSC
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.modeld.constants import ModelConstants


class _FakeParams:
  def __init__(self, enabled):
    self._enabled = enabled

  def get_bool(self, key):
    return self._enabled if key == 'dp_lon_dtsc' else False


def _dtsc(enabled):
  with patch('dragonpilot.selfdrive.controls.lib.lon_dtsc.Params', lambda: _FakeParams(enabled)):
    return DTSC()


def _model(yaw_rate=0.0, v=20.0):
  n = ModelConstants.IDX_N
  return SimpleNamespace(
    position=SimpleNamespace(x=list(np.linspace(0, 100, n)), y=[0.0] * n),
    velocity=SimpleNamespace(x=[v] * n),
    orientationRate=SimpleNamespace(z=[yaw_rate] * n),
  )


class TestDTSC(OpenpilotTestCase):
  def test_disabled_returns_base_constraints(self):
    d = _dtsc(enabled=False)
    a_min, a_max = d.get_mpc_constraints(_model(yaw_rate=0.3), 20.0, -3.0, 2.0)
    assert len(a_min) == len(T_IDXS_MPC) == len(a_max)
    assert np.all(a_min == -3.0)
    assert np.all(a_max == 2.0)
    assert not d.active

  def test_enabled_straight_road_no_tightening(self):
    d = _dtsc(enabled=True)
    a_min, a_max = d.get_mpc_constraints(_model(yaw_rate=0.0), 20.0, -3.0, 2.0)
    assert np.all(a_min >= -3.0)
    assert np.all(a_max <= 2.0)
    assert np.all(a_min <= a_max)

  def test_enabled_curve_tightens_a_max(self):
    d = _dtsc(enabled=True)
    # strong sustained yaw rate at speed = sharp curve ahead
    a_min, a_max = None, None
    for _ in range(20):
      a_min, a_max = d.get_mpc_constraints(_model(yaw_rate=0.25), 20.0, -3.0, 2.0)
    assert np.all(a_min <= a_max)
    assert np.min(a_max) < 2.0  # curve constraint bites somewhere on horizon

  def test_invalid_model_fails_safe(self):
    d = _dtsc(enabled=True)
    a_min, a_max = d.get_mpc_constraints(None, 20.0, -3.0, 2.0)
    assert len(a_min) == len(T_IDXS_MPC)
    assert np.all(a_min <= a_max)
