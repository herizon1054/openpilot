"""dp - RADAR_STATUS is 0 at a standstill on non-US cars, this must not report the radar as unavailable."""
import pytest

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint
from opendbc.car.can_definitions import CanData
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.radar_interface import RadarInterface
from opendbc.car.toyota.values import CAR, DBC, ToyotaFlags


def radar_errors(candidate, status, pre_fault, send_status=True):
  CP = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False)
  RI = RadarInterface(CP)
  packer = CANPacker(DBC[candidate][Bus.radar])
  base = 0x180 if CP.flags & ToyotaFlags.TSS2 else 0x210
  ret = None
  for i in range(1, 40):
    msgs = [packer.make_can_msg(addr, 1, {"COUNTER": i}) for addr in range(base, base + 0x20)]
    if send_status:
      msgs.append(packer.make_can_msg("STATUS_MSG", 1, {"RADAR_STATUS": status, "RADAR_PRE_FAULT": pre_fault}))
    ret = RI.update([(int(5e7 * i), [CanData(*m) for m in msgs])]) or ret
  assert ret is not None
  return ret.errors


@pytest.mark.parametrize("candidate", [CAR.TOYOTA_PRIUS, CAR.TOYOTA_PRIUS_V, CAR.TOYOTA_RAV4H, CAR.TOYOTA_COROLLA_TSS2])
@pytest.mark.parametrize("status, pre_fault, unavailable", [
  (1, 0, False),  # ok
  (0, 0, False),  # standstill on non-US cars
  (3, 0, True),   # dirty or obstructed, TSS2
  (2, 0, True),   # undefined
  (3, 3, True),
  (1, 3, True),   # pre-fault, unchanged from upstream
])
def test_radar_status(candidate, status, pre_fault, unavailable):
  errors = radar_errors(candidate, status, pre_fault)
  assert not errors.canError
  assert errors.radarUnavailableTemporary == unavailable


def test_missing_status_msg():
  assert radar_errors(CAR.TOYOTA_PRIUS, 0, 0, send_status=False).canError
