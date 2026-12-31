"""dp - Toyota auto brake hold (ported from dplcc / Candy0707/openpilot master-dev).

Drives the real carstate -> carcontroller path of a Corolla TSS2 with simulated CAN:
stopped in D with cruise off, the forwarded PRE_COLLISION_2 must turn into a hold
(DSS1GDRV = -2.0) after the 0.5 s timer, and SPEED mode must wait for 18 km/h first.
Also guards the DBC: create_brake_hold_command forwards 19 PRE_COLLISION_2 signals,
so a DBC missing any of them raises KeyError in carcontroller (card dies onroad).
"""
import pytest

from opendbc.can import CANPacker, CANParser
from opendbc.car import structs
from opendbc.car.dp_params import DP_CAR
from opendbc.car.toyota import toyotacan
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, DBC, ToyotaFlags, ToyotaSafetyFlags
from opendbc.car import Bus

DBC_NAME = DBC[CAR.TOYOTA_COROLLA_TSS2][Bus.pt]


def test_dbc_has_forwarded_signals():
  parser = CANParser(DBC_NAME, [("PRE_COLLISION_2", float('nan'))], 2)
  missing = set(toyotacan.PRE_COLLISION_2_FWD_SIGNALS) - set(parser.vl["PRE_COLLISION_2"].keys())
  assert not missing, f"PRE_COLLISION_2 missing in {DBC_NAME}: {sorted(missing)}"
  toyotacan.create_brake_hold_command(CANPacker(DBC_NAME), 0, parser.vl["PRE_COLLISION_2"], True)


def _run(mode: int, moving_kph: float) -> float | None:
  DP_CAR["dp_toyota_auto_brake_hold"] = mode > 0
  DP_CAR["dp_toyota_auto_brake_hold_speed"] = mode == 2
  try:
    fingerprint = {0: {}, 1: {}, 2: {0x343: 8, 0x344: 8}}
    CP = CarInterface.get_params(CAR.TOYOTA_COROLLA_TSS2, fingerprint, [], alpha_long=False, is_release=False, docs=False)
  finally:
    DP_CAR.pop("dp_toyota_auto_brake_hold", None)
    DP_CAR.pop("dp_toyota_auto_brake_hold_speed", None)
  assert bool(CP.flags & ToyotaFlags.AUTO_BRAKE_HOLD) == (mode > 0)
  assert bool(CP.safetyConfigs[0].safetyParam & ToyotaSafetyFlags.AUTO_BRAKE_HOLD) == (mode > 0)

  CI = CarInterface(CP)
  packer = CANPacker(DBC_NAME)
  out = CANParser(DBC_NAME, [("PRE_COLLISION_2", float('nan'))], 0)
  CC = structs.CarControl().as_reader()
  for i in range(400):
    t = int(i * 1e7)
    speed = moving_kph if i < 150 else 0.  # drive 1.5 s, then stop
    msgs = [
      packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": speed for w in ("FL", "FR", "RL", "RR")}),
      packer.make_can_msg("GEAR_PACKET", 0, {"GEAR": 0}),  # D
      packer.make_can_msg("PCM_CRUISE", 0, {"GAS_RELEASED": 1, "CRUISE_ACTIVE": 0}),
      packer.make_can_msg("BRAKE_MODULE", 0, {"BRAKE_PRESSED": 0}),
      packer.make_can_msg("BRAKE", 0, {"BRAKE_FORCE": 2720}),
      packer.make_can_msg("ESP_CONTROL", 0, {"BRAKE_LIGHTS_ACC": 1}),
      packer.make_can_msg("PRE_COLLISION_2", 2, {"DSS1GDRV": 0.}),
    ]
    CI.update([(t, msgs)])
    _, sends = CI.apply(CC, t)
    for addr, dat, bus in sends:
      if addr == 0x344:
        out.update([(t, [(addr, dat, bus)])])
        if out.vl["PRE_COLLISION_2"]["DSS1GDRV"] < -1.9:
          assert CI.CS.auto_brake_hold_active
          return i * 0.01
  return None


@pytest.mark.parametrize("mode, kph, holds", [(0, 30., False), (1, 12., True), (2, 12., False), (2, 30., True)])
def test_hold(mode, kph, holds):
  held_at = _run(mode, kph)
  assert (held_at is not None) == holds
  if holds:
    assert 1.9 < held_at < 2.2  # stopped at 1.5 s + 0.5 s timer


@pytest.mark.parametrize("mode", [0, 1])
def test_forward_camera_while_driving(mode):
  """Like candy: with the feature on, panda blocks the camera's 0x344 at all speeds, so openpilot
  must forward it unchanged while driving - including a stock PCS braking request."""
  DP_CAR["dp_toyota_auto_brake_hold"] = mode > 0
  DP_CAR["dp_toyota_auto_brake_hold_speed"] = False
  try:
    CP = CarInterface.get_params(CAR.TOYOTA_COROLLA_TSS2, {0: {}, 1: {}, 2: {0x343: 8, 0x344: 8}}, [],
                                 alpha_long=False, is_release=False, docs=False)
  finally:
    DP_CAR.pop("dp_toyota_auto_brake_hold", None)
    DP_CAR.pop("dp_toyota_auto_brake_hold_speed", None)
  CI = CarInterface(CP)
  packer = CANPacker(DBC_NAME)
  out = CANParser(DBC_NAME, [("PRE_COLLISION_2", float('nan'))], 0)
  CC = structs.CarControl().as_reader()
  camera = {"DSS1GDRV": -3.0, "PCSALM": 1, "PREFILL": 1, "PBRTRGR": 1, "PCSWAR": 1, "IBTRGR": 1}
  sent = 0
  for i in range(200):
    t = int(i * 1e7)
    msgs = [
      packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": 50. for w in ("FL", "FR", "RL", "RR")}),
      packer.make_can_msg("GEAR_PACKET", 0, {"GEAR": 0}),
      packer.make_can_msg("PCM_CRUISE", 0, {"GAS_RELEASED": 1, "CRUISE_ACTIVE": 0}),
      packer.make_can_msg("BRAKE_MODULE", 0, {"BRAKE_PRESSED": 0}),
      packer.make_can_msg("PRE_COLLISION_2", 2, camera),
    ]
    CI.update([(t, msgs)])
    _, sends = CI.apply(CC, t)
    for addr, dat, bus in sends:
      if addr == 0x344:
        sent += 1
        out.update([(t, [(addr, dat, bus)])])
        for sig, val in camera.items():
          assert abs(out.vl["PRE_COLLISION_2"][sig] - val) < 1e-6, sig
  assert not CI.CS.auto_brake_hold_active
  if mode:
    assert sent >= 95  # 50 Hz for 2 s (first frames wait for the camera message)
  else:
    assert sent == 0   # feature off: stock forwarding, openpilot sends nothing
