"""dp - longitudinal mode: resolve/publish against real car interfaces and real Params."""
import pytest

from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.dp_params import DP_LON_MODE
from dragonpilot.selfdrive.controls.lib.lon_mode import Caps, LonMode, LonModeResolver, openpilot_selected, read_caps

COROLLA_TSS2 = "TOYOTA_COROLLA_TSS2"     # openpilot by default, stock selectable
RAV4_2022 = "TOYOTA_RAV4_TSS2_2022"      # radar ACC: alpha
CIVIC_NIDEC = "HONDA_CIVIC"
CRV_BOSCH = "HONDA_CRV_5G"
TUCSON = "HYUNDAI_TUCSON_4TH_GEN"
VOLT = "CHEVROLET_VOLT"                  # gateway: openpilot only
MAZDA = "MAZDA_CX5_2022"                 # stock only


@pytest.fixture
def params():
  with OpenpilotPrefix():
    yield Params()
  DP_LON_MODE.reset()


def start(params, candidate):
  """What card.py + get_car() do on every start."""
  resolver = LonModeResolver(params)
  alpha_long = resolver.resolve(candidate)
  CP = interfaces[candidate].get_params(candidate, gen_empty_fingerprint(), [], alpha_long, False, docs=False)
  resolver.publish(CP)
  return CP


@pytest.mark.parametrize("candidate, caps, op_long", [
  (COROLLA_TSS2, Caps.BOTH_OPENPILOT, True),
  (CIVIC_NIDEC, Caps.BOTH_OPENPILOT, True),
  (RAV4_2022, Caps.BOTH_STOCK, False),
  (CRV_BOSCH, Caps.BOTH_STOCK, False),
  (TUCSON, Caps.BOTH_STOCK, False),
  (VOLT, Caps.OPENPILOT_ONLY, True),
  (MAZDA, Caps.STOCK_ONLY, False),
])
def test_default_and_choice(params, candidate, caps, op_long):
  CP = start(params, candidate)
  assert CP.openpilotLongitudinalControl == op_long
  assert read_caps(params, CP) == caps
  selectable = caps in (Caps.BOTH_STOCK, Caps.BOTH_OPENPILOT)
  key = "AlphaLongitudinalEnabled" if caps == Caps.BOTH_STOCK else "dp_lon_mode"

  for mode in (LonMode.STOCK, LonMode.OPENPILOT, LonMode.STOCK):
    params.put(key, bool(mode) if caps == Caps.BOTH_STOCK else mode, block=True)
    CP = start(params, candidate)
    assert CP.openpilotLongitudinalControl == (bool(mode) if selectable else op_long)
    assert read_caps(params, CP) == caps  # the choice must not change the options


def test_car_change_drops_choice(params):
  start(params, RAV4_2022)
  params.put_bool("AlphaLongitudinalEnabled", True, block=True)
  assert start(params, RAV4_2022).openpilotLongitudinalControl
  # must not carry over: this would disable the radar (AEB) of the CR-V
  assert not start(params, CRV_BOSCH).openpilotLongitudinalControl
  params.put("dp_lon_mode", LonMode.STOCK, block=True)
  assert start(params, COROLLA_TSS2).openpilotLongitudinalControl


def test_unrecognized_car_keeps_choice(params):
  start(params, COROLLA_TSS2)
  params.put("dp_lon_mode", LonMode.STOCK, block=True)
  mock = start(params, "MOCK")
  assert read_caps(params, mock) == Caps.UNKNOWN
  assert not start(params, COROLLA_TSS2).openpilotLongitudinalControl


@pytest.mark.parametrize("candidate, legacy, op_long", [
  (COROLLA_TSS2, "dp_toyota_stock_lon", False),
  (CIVIC_NIDEC, "dp_honda_nidec_stock_long", False),
  (CIVIC_NIDEC, "dp_toyota_stock_lon", True),  # other brand's toggle never applied
])
def test_migration(params, candidate, legacy, op_long):
  params.put_bool(legacy, True, block=True)
  assert start(params, candidate).openpilotLongitudinalControl == op_long
  assert start(params, candidate).openpilotLongitudinalControl == op_long
  assert params.get(legacy) is None


def test_existing_alpha_choice_survives_update(params):
  params.put_bool("AlphaLongitudinalEnabled", True, block=True)
  assert start(params, CRV_BOSCH).openpilotLongitudinalControl
  assert start(params, CRV_BOSCH).openpilotLongitudinalControl


@pytest.mark.parametrize("candidate", [COROLLA_TSS2, CIVIC_NIDEC, RAV4_2022, CRV_BOSCH, TUCSON, VOLT, MAZDA])
def test_shown_before_first_start(params, candidate):
  CP = interfaces[candidate].get_params(candidate, gen_empty_fingerprint(), [], False, False, docs=False)
  before = read_caps(params, CP)
  start(params, candidate)
  assert before == read_caps(params, CP)
  assert read_caps(params, None) == Caps.UNKNOWN


@pytest.mark.parametrize("candidate, default, key", [
  (COROLLA_TSS2, True, "dp_lon_mode"),
  (RAV4_2022, False, "AlphaLongitudinalEnabled"),
  (VOLT, True, None),
  (MAZDA, False, None),
])
def test_openpilot_selected_follows_the_setting_at_once(params, candidate, default, key):
  assert not openpilot_selected(params, None)
  CP = start(params, candidate)
  assert openpilot_selected(params, CP) == default
  if key is not None:
    params.put(key, (not default) if key == "AlphaLongitudinalEnabled" else int(not default), block=True)  # no start() after it
    assert openpilot_selected(params, CP) != default
