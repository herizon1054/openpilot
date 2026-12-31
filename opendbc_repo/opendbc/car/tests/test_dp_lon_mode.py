"""dp - every car must be able to run in each longitudinal mode it offers (stock ACC / openpilot)."""
import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.dp_params import DP_LON_MODE
from opendbc.car.values import PLATFORMS


@pytest.mark.parametrize("mode", ["stock", "openpilot"])
@pytest.mark.parametrize("candidate", sorted(PLATFORMS))
def test_sends_valid_messages(candidate, mode):
  fingerprint = gen_empty_fingerprint()
  fingerprint[1][0x40] = 8  # VW MQB: gateway harness, the one that offers openpilot longitudinal
  try:
    DP_LON_MODE.reset(stock=mode == "stock")
    CP = interfaces[candidate].get_params(candidate, fingerprint, [], mode == "openpilot", False, docs=False)
  finally:
    DP_LON_MODE.reset()
  if CP.dashcamOnly or interfaces[candidate].CarController is None:
    pytest.skip("not controllable")

  CI = interfaces[candidate](CP)
  CC = structs.CarControl()
  CC.enabled = CC.latActive = True
  CC.longActive = CP.openpilotLongitudinalControl
  CC = CC.as_reader()
  for i in range(110):
    CI.update([])
    for addr, dat, _ in CI.apply(CC, i * 10_000_000)[1]:
      assert addr > 0 and len(dat) > 0, f"message missing from the DBC, {addr=}"
