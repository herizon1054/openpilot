"""
dp - longitudinal mode: one "stock ACC / openpilot" choice for every brand.

Replaces dp_toyota_stock_lon and dp_honda_nidec_stock_long, and moves the upstream alpha toggle
into the same setting.

Params:
  AlphaLongitudinalEnabled  the choice on alpha cars. Kept as is, so the mici UI (unchanged) still works.
  dp_lon_mode               the choice on cars that default to openpilot: STOCK / OPENPILOT.
  dp_lon_mode_caps          what this car can do, see Caps. Drives which options tici/tizi and dashy show.
  dp_lon_mode_car           fingerprint the choice belongs to. On another car both choices go back to
                            default, so "openpilot" picked on one car can never silently disable the
                            radar (and AEB) of the next one.

Defaults follow docs/CARS.md: "openpilot available" (alpha) -> stock, "openpilot" -> openpilot.
"""
from openpilot.common.swaglog import cloudlog

from opendbc.car.dp_params import DP_LON_MODE

MODE_PARAM = "dp_lon_mode"
ALPHA_PARAM = "AlphaLongitudinalEnabled"
CAPS_PARAM = "dp_lon_mode_caps"
CAR_PARAM = "dp_lon_mode_car"

MOCK_CANDIDATE = "MOCK"

# brand -> replaced per-brand "use stock" toggle
LEGACY_STOCK_PARAMS = {
  "toyota": "dp_toyota_stock_lon",
  "honda": "dp_honda_nidec_stock_long",
}


class LonMode:
  STOCK = 0
  OPENPILOT = 1


class Caps:
  UNKNOWN = 0            # no car identified yet
  STOCK_ONLY = 1         # no openpilot longitudinal in the code
  OPENPILOT_ONLY = 2     # no stock ACC to fall back to (panda safety / harness)
  BOTH_STOCK = 3         # both, defaults to stock: openpilot longitudinal is alpha and may disable AEB
  BOTH_OPENPILOT = 4     # both, defaults to openpilot


def caps_from_car_params(CP, stock_selectable: bool) -> int:
  if CP.alphaLongitudinalAvailable:
    return Caps.BOTH_STOCK
  if stock_selectable:
    return Caps.BOTH_OPENPILOT
  return Caps.OPENPILOT_ONLY if CP.openpilotLongitudinalControl else Caps.STOCK_ONLY


def read_caps(params, CP) -> int:
  """Capabilities of the car the UI is showing (CP from CarParamsPersistent, may be None)."""
  if CP is None or CP.brand in ("", "mock"):
    return Caps.UNKNOWN
  if CP.carFingerprint and params.get(CAR_PARAM) == CP.carFingerprint:
    return params.get(CAPS_PARAM) or Caps.UNKNOWN

  # Not driven since this feature was installed (or since a dp reset): work it out from the last
  # CarParams, so the setting is usable right away. The next start stores the exact answer.
  if CP.brand in LEGACY_STOCK_PARAMS and params.get_bool(LEGACY_STOCK_PARAMS[CP.brand]):
    return Caps.UNKNOWN  # the old toggle hid what the car defaults to
  return caps_from_car_params(CP, CP.brand in LEGACY_STOCK_PARAMS and CP.openpilotLongitudinalControl)


def openpilot_selected(params, CP) -> bool:
  """Longitudinal Mode as it is set now. CarParams only follow on the next start."""
  caps = read_caps(params, CP)
  if caps == Caps.BOTH_STOCK:
    return params.get_bool(ALPHA_PARAM)
  if caps == Caps.BOTH_OPENPILOT:
    return params.get(MODE_PARAM, return_default=True) == LonMode.OPENPILOT
  if caps == Caps.UNKNOWN:
    return CP is not None and CP.openpilotLongitudinalControl
  return caps == Caps.OPENPILOT_ONLY


def _brand(candidate: str) -> str:
  from opendbc.car.car_helpers import interfaces
  return interfaces[candidate].__module__.split(".")[-2]


class LonModeResolver:
  """Used by card.py: resolve() is called by get_car() once the car is known, publish() after it."""

  def __init__(self, params):
    self.params = params

  def _migrate(self, candidate: str) -> None:
    """One-time import of the per-brand toggles this replaces."""
    legacy = LEGACY_STOCK_PARAMS.get(_brand(candidate))
    if legacy is not None and self.params.get_bool(legacy):
      self.params.put(MODE_PARAM, LonMode.STOCK, block=True)
      self.params.remove(ALPHA_PARAM)  # the old toggle overruled alpha too
    for key in LEGACY_STOCK_PARAMS.values():
      self.params.remove(key)

  def resolve(self, candidate: str) -> bool:
    """Returns alpha_long, and puts the stock request where the brand interfaces read it."""
    DP_LON_MODE.reset()
    if candidate == MOCK_CANDIDATE:
      return False

    prev_car = self.params.get(CAR_PARAM)
    if prev_car is None:
      self._migrate(candidate)
    elif prev_car != candidate:
      cloudlog.warning(f"dp_lon_mode: car changed {prev_car} -> {candidate}, back to default")
      self.params.put(MODE_PARAM, LonMode.OPENPILOT, block=True)
      self.params.remove(ALPHA_PARAM)

    DP_LON_MODE.reset(stock=self.params.get(MODE_PARAM) == LonMode.STOCK)
    return self.params.get_bool(ALPHA_PARAM)

  def publish(self, CP) -> None:
    """Store what the car can do, for the UIs."""
    if CP.carFingerprint == MOCK_CANDIDATE:
      return

    caps = caps_from_car_params(CP, DP_LON_MODE.stock_selectable)
    self.params.put(CAPS_PARAM, caps, block=True)
    self.params.put(CAR_PARAM, str(CP.carFingerprint), block=True)
    cloudlog.warning(f"dp_lon_mode: {CP.carFingerprint} caps={caps} openpilotLongitudinalControl={CP.openpilotLongitudinalControl}")
