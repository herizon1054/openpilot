from types import SimpleNamespace

import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib import desire_helper
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper

State = log.LaneChangeState
LANE_CHANGE_DURATION = 4.0  # s, how long the fake model reports a lane change after each desire pulse


class Sim:
  """Runs DesireHelper at 20 Hz against a fake model that changes one lane per desire rising edge."""
  def __init__(self, monkeypatch, auto_sec):
    self.t = 100.0
    monkeypatch.setattr(desire_helper.time, "monotonic", lambda: self.t)
    self.DH = DesireHelper(dp_lat_lca_speed=20, dp_lat_lca_auto_sec=auto_sec)
    self.pulses = []
    self.prev_desire = log.Desire.none

  def run(self, seconds, left=False, right=False, torque=0, lat_active=True, blindspot=False):
    for _ in range(round(seconds / DT_MDL)):
      self.t += DT_MDL
      changing = bool(self.pulses) and self.t - self.pulses[-1][0] < LANE_CHANGE_DURATION
      CS = SimpleNamespace(vEgo=25., leftBlinker=left, rightBlinker=right, leftBlindspot=blindspot, rightBlindspot=blindspot,
                           steeringPressed=torque != 0, steeringTorque=torque)
      self.DH.update(CS, lat_active, 0.9 if changing else 0.0, False, False)
      if self.DH.desire != self.prev_desire and self.DH.desire != log.Desire.none:
        self.pulses.append((self.t, self.DH.desire))
      self.prev_desire = self.DH.desire


@pytest.mark.parametrize("auto_sec", [0.5, 1.0, 3.0, 5.0])
@pytest.mark.parametrize("side", ["left", "right"])
def test_blinker_held_changes_one_lane_only(monkeypatch, auto_sec, side):
  sim = Sim(monkeypatch, auto_sec)
  sim.run(1.0)
  sim.run(30.0, **{side: True})
  assert len(sim.pulses) == 1
  assert sim.DH.lane_change_state == State.preLaneChange


def test_nudge_starts_the_next_lane(monkeypatch):
  sim = Sim(monkeypatch, 1.0)
  sim.run(10.0, left=True)
  sim.run(0.5, left=True, torque=1)
  sim.run(10.0, left=True)
  assert len(sim.pulses) == 2


def test_new_blinker_rearms_auto(monkeypatch):
  sim = Sim(monkeypatch, 1.0)
  sim.run(10.0, left=True)
  sim.run(0.5)
  sim.run(10.0, left=True)
  assert len(sim.pulses) == 2


def test_lat_active_dropout_does_not_rearm(monkeypatch):
  sim = Sim(monkeypatch, 1.0)
  sim.run(10.0, left=True)
  sim.run(0.2, left=True, lat_active=False)
  sim.run(10.0, left=True)
  assert len(sim.pulses) == 1


def test_blindspot_delays_auto(monkeypatch):
  sim = Sim(monkeypatch, 1.0)
  sim.run(5.0, left=True, blindspot=True)
  assert not sim.pulses
  sim.run(10.0, left=True)
  assert len(sim.pulses) == 1


def test_auto_off_needs_nudge(monkeypatch):
  sim = Sim(monkeypatch, 0.0)
  sim.run(10.0, left=True)
  assert not sim.pulses
  sim.run(0.5, left=True, torque=1)
  assert len(sim.pulses) == 1
