import time
from unittest.mock import patch

from dragonpilot.selfdrive.controls.lib.human_turn_detection import HumanTurnDetection, HTDState


def make_htd():
  with patch("dragonpilot.selfdrive.controls.lib.human_turn_detection.Params"):
    htd = HumanTurnDetection()
  htd._enabled = True
  htd._last_params_read = time.monotonic() + 100  # avoid param refresh
  return htd


def test_trigger_and_resume():
  htd = make_htd()
  # sustained large manual turn triggers after 0.1s debounce
  allowed, state = htd.update(True, False, 90.0, 3.0, 3.0, True)
  assert allowed and state == HTDState.INACTIVE
  time.sleep(0.15)
  allowed, state = htd.update(True, False, 90.0, 3.0, 3.0, True)
  assert not allowed and state == HTDState.MANUAL_TURN
  # hands off releases to ramping, still not allowed
  allowed, state = htd.update(True, False, 10.0, 0.0, 3.0, False)
  assert not allowed and state == HTDState.RAMPING
  time.sleep(0.6)
  allowed, state = htd.update(True, False, 10.0, 0.0, 3.0, False)
  assert allowed and state == HTDState.INACTIVE


def test_guards():
  htd = make_htd()
  # cruise enabled: never intervenes
  allowed, state = htd.update(True, True, 90.0, 3.0, 3.0, True)
  assert allowed and state == HTDState.INACTIVE
  # too fast
  allowed, state = htd.update(True, False, 90.0, 3.0, 20.0, True)
  assert allowed and state == HTDState.INACTIVE
  # disabled
  htd._enabled = False
  allowed, state = htd.update(True, False, 90.0, 3.0, 3.0, True)
  assert allowed and state == HTDState.INACTIVE
