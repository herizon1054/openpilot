"""dp - TSS2 smooth longitudinal (ported from sunnypilot master ToyotaTSS2Smooth)."""
import numpy as np
import pytest

from opendbc.car.dp_params import DP_CAR
from opendbc.car.toyota.carcontroller import get_long_tune
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, CarControllerParams, ToyotaFlags

STOCK_KI = ([2., 5.], [0.5, 0.25])
SMOOTH_KI = ([0., 3., 5., 10., 25., 36.], [0.46, 0.46, 0.31, 0.22, 0.20, 0.19])


def _get_cp(candidate, smooth, stock_lon=False):
  DP_CAR["dp_toyota_tss2_smooth"] = smooth
  DP_CAR["dp_toyota_stock_lon"] = stock_lon
  try:
    return CarInterface.get_params(candidate, {i: {} for i in range(8)}, [], alpha_long=False, is_release=False, docs=False)
  finally:
    DP_CAR.pop("dp_toyota_tss2_smooth", None)
    DP_CAR.pop("dp_toyota_stock_lon", None)


@pytest.mark.parametrize("candidate, smooth, stock_lon, expected", [
  (CAR.TOYOTA_COROLLA_TSS2, True, False, True),
  (CAR.TOYOTA_COROLLA_TSS2, False, False, False),
  (CAR.TOYOTA_COROLLA_TSS2, True, True, False),   # stock longitudinal
  (CAR.TOYOTA_COROLLA, True, False, False),       # TSS-P
  (CAR.TOYOTA_RAV4_TSS2_2022, True, False, False),  # radar ACC without alpha long
])
def test_flag(candidate, smooth, stock_lon, expected):
  on, off = _get_cp(candidate, smooth, stock_lon), _get_cp(candidate, False, stock_lon)
  assert bool(on.flags & ToyotaFlags.TSS2_SMOOTH) == expected
  # only the flag may change: panda safety must be untouched
  assert on.flags & ~ToyotaFlags.TSS2_SMOOTH == off.flags
  assert on.safetyConfigs[0].safetyParam == off.safetyConfigs[0].safetyParam


@pytest.mark.parametrize("smooth, ki", [(False, STOCK_KI), (True, SMOOTH_KI)])
def test_ki_curve(smooth, ki):
  CP = _get_cp(CAR.TOYOTA_COROLLA_TSS2, smooth)
  for v in np.linspace(0., 45., 91):
    pid = get_long_tune(CP, CarControllerParams(CP))
    pid.update(0.1, speed=v)
    assert pid.i == pytest.approx(0.1 * np.interp(v, *ki) * 0.03)
