"""dp - TSS-P cars that restart with just an acceleration request ignore the PCM standstill state (CRUISE_STATE == 7)."""
import pytest

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint
from opendbc.car.can_definitions import CanData
from opendbc.car.dp_params import DP_LON_MODE
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, DBC, ToyotaFlags

NO_STOP_TIMER_CARS = {CAR.TOYOTA_RAV4H, CAR.TOYOTA_HIGHLANDER, CAR.TOYOTA_SIENNA, CAR.TOYOTA_PRIUS_V}


def pcm_standstill(candidate, sdsu, cruise_state=7):
  fingerprint = gen_empty_fingerprint()
  if sdsu:
    fingerprint[0][0x2FF] = 8
  CP = CarInterface.get_params(candidate, fingerprint, [], False, False, False)
  CI = CarInterface(CP)
  packer = CANPacker(DBC[candidate][Bus.pt])
  for i in range(5):
    addr, dat, bus = packer.make_can_msg("PCM_CRUISE", 0, {"CRUISE_STATE": cruise_state, "CRUISE_ACTIVE": 1})
    CS = CI.update([(int(1e7 * (i + 1)), [CanData(addr, dat, bus)])])
  assert CS.cruiseState.enabled
  return CP, CS.cruiseState.standstill


def test_list():
  assert {c for c in CAR if c.config.flags & ToyotaFlags.NO_STOP_TIMER} == NO_STOP_TIMER_CARS


@pytest.mark.parametrize("candidate", sorted(NO_STOP_TIMER_CARS))
def test_listed_cars(candidate, monkeypatch):
  CP, standstill = pcm_standstill(candidate, sdsu=True)
  assert CP.openpilotLongitudinalControl and not standstill

  # stock longitudinal still reports it: no sDSU, or stock mode selected
  CP, standstill = pcm_standstill(candidate, sdsu=False)
  assert not CP.openpilotLongitudinalControl and standstill
  monkeypatch.setattr(type(DP_LON_MODE), "use_stock", lambda self: True)
  CP, standstill = pcm_standstill(candidate, sdsu=True)
  assert not CP.openpilotLongitudinalControl and standstill


@pytest.mark.parametrize("candidate", [CAR.TOYOTA_PRIUS, CAR.TOYOTA_RAV4, CAR.TOYOTA_COROLLA, CAR.TOYOTA_COROLLA_TSS2, CAR.TOYOTA_RAV4_TSS2])
def test_other_cars_unchanged(candidate):
  CP, standstill = pcm_standstill(candidate, sdsu=not candidate.config.flags & ToyotaFlags.TSS2)
  assert CP.openpilotLongitudinalControl and standstill
  assert not pcm_standstill(candidate, sdsu=True, cruise_state=8)[1]
