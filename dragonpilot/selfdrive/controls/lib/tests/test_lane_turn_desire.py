from unittest.mock import patch

from openpilot.cereal import log
from dragonpilot.selfdrive.controls.lib.lane_turn_desire import LaneTurnController


def make_ltd():
  with patch("dragonpilot.selfdrive.controls.lib.lane_turn_desire.Params") as mock_params:
    mock_params.return_value.get_bool.return_value = True
    mock_params.return_value.get.return_value = 20
    return LaneTurnController()


def test_turn_desire_weak_lane():
  ltd = make_ltd()
  ltd.update_lane_turn(False, False, True, False, 3.0, lane_line_probs=[0.9, 0.2])
  assert ltd.get_turn_desire() == log.Desire.turnLeft


def test_no_desire_strong_lane_or_fast_or_blindspot():
  ltd = make_ltd()
  ltd.update_lane_turn(False, False, True, False, 3.0, lane_line_probs=[0.9, 0.9])
  assert ltd.get_turn_desire() == log.Desire.none
  ltd.update_lane_turn(False, False, False, True, 10.0, lane_line_probs=[0.2, 0.2])
  assert ltd.get_turn_desire() == log.Desire.none
  ltd.update_lane_turn(True, False, True, False, 3.0, lane_line_probs=[0.2, 0.2])
  assert ltd.get_turn_desire() == log.Desire.none


def test_latch():
  ltd = make_ltd()
  ltd.update_lane_turn(False, False, True, False, 3.0, lane_line_probs=[0.2, 0.2])
  assert ltd.get_turn_desire() == log.Desire.turnLeft
  # lane lines strong again but latched while blinker held
  ltd.update_lane_turn(False, False, True, False, 3.0, lane_line_probs=[0.9, 0.9])
  assert ltd.get_turn_desire() == log.Desire.turnLeft
  ltd.update_lane_turn(False, False, False, False, 3.0, lane_line_probs=[0.9, 0.9])
  assert ltd.get_turn_desire() == log.Desire.none
