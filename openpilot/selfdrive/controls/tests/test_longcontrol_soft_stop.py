"""dp1.0_crazy 煞停柔化（只限 Toyota）測試。

- 非 Toyota：輸出與原廠 v1.0 longcontrol（下面逐字保留的參考實作）逐位元相同
- Toyota：stopping 滑行段輸出 min(a_target, -0.20)，靜止後以 SOFT_STOP_HOLD_RATE 加深到 stopAccel
"""
import random
from types import SimpleNamespace as NS

import numpy as np

from openpilot.common.pid import PIDController
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState, long_control_state_trans, \
                                                         STOPPING_ROLL_MIN_DECEL, SOFT_STOP_HOLD_RATE

LIMITS = (-3.5, 2.0)


class _StockLongControl:
  """原廠 v1.0（dp1.0_crazy b4146ff）的 LongControl，作為比對基準。"""
  def __init__(self, CP):
    self.CP = CP
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController(0.0, (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV), rate=1 / DT_CTRL)
    self.last_output_accel = 0.0

  def update(self, active, CS, a_target, should_stop, accel_limits):
    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]
    self.long_control_state = long_control_state_trans(active, self.long_control_state, should_stop,
                                                       CS.brakePressed, CS.cruiseState.standstill)
    if self.long_control_state == LongCtrlState.off:
      self.pid.reset()
      output_accel = 0.
    elif self.long_control_state == LongCtrlState.stopping:
      output_accel = self.last_output_accel
      if output_accel > self.CP.stopAccel:
        output_accel = min(output_accel, 0.0)
        output_accel -= 1.0 * DT_CTRL
      self.pid.reset()
    else:
      error = a_target - CS.aEgo
      output_accel = self.pid.update(error, speed=CS.vEgo, feedforward=a_target)
    self.last_output_accel = np.clip(output_accel, accel_limits[0], accel_limits[1])
    return self.last_output_accel


def _cp(brand, kiV=(0.,)):
  return NS(brand=brand, stopAccel=-2.0, longitudinalTuning=NS(kiBP=[0.] * len(kiV), kiV=list(kiV)))


def _cs(v, a, standstill, brake=False, cruise_standstill=False):
  return NS(vEgo=v, aEgo=a, standstill=standstill, brakePressed=brake, cruiseState=NS(standstill=cruise_standstill))


def _random_drive(seed, n=3000):
  rng = random.Random(seed)
  v = 5.0
  for _ in range(n):
    v = max(0.0, v + rng.uniform(-0.3, 0.25))
    standstill = v < 0.05 and rng.random() < 0.7
    yield (rng.random() > 0.02, _cs(v, rng.uniform(-2, 1.5), standstill, brake=rng.random() < 0.02,
                                    cruise_standstill=rng.random() < 0.01),
           rng.uniform(-2.5, 1.5), (v < 0.3 and rng.random() < 0.8) or rng.random() < 0.05)


def test_non_toyota_bit_identical():
  for brand, kiV in [("honda", (0.5,)), ("hyundai", (0.0,)), ("ford", (0.5,)), ("gm", (0.3,))]:
    for seed in range(5):
      new, ref = LongControl(_cp(brand, kiV)), _StockLongControl(_cp(brand, kiV))
      for active, CS, a_target, should_stop in _random_drive(seed):
        out_new = new.update(active, CS, a_target, should_stop, LIMITS)
        out_ref = ref.update(active, CS, a_target, should_stop, LIMITS)
        assert out_new == out_ref, (brand, seed)
        assert new.long_control_state == ref.long_control_state


def test_toyota_rolling_follows_plan():
  lc = LongControl(_cp("toyota"))
  assert lc.update(True, _cs(0.25, -0.5, False), -0.4, True, LIMITS) == -0.4
  assert lc.long_control_state == LongCtrlState.stopping
  assert lc.update(True, _cs(0.1, -0.3, False), -0.05, True, LIMITS) == STOPPING_ROLL_MIN_DECEL
  assert lc.update(True, _cs(0.1, -0.3, False), 0.05, True, LIMITS) == STOPPING_ROLL_MIN_DECEL


def test_toyota_standstill_ramps_to_stop_accel():
  lc = LongControl(_cp("toyota"))
  lc.update(True, _cs(0.1, -0.3, False), -0.05, True, LIMITS)
  outs = [lc.update(True, _cs(0.0, 0.0, True), -0.05, True, LIMITS) for _ in range(300)]
  assert abs(outs[0] - (STOPPING_ROLL_MIN_DECEL - SOFT_STOP_HOLD_RATE * DT_CTRL)) < 1e-9
  assert all(b <= a for a, b in zip(outs, outs[1:], strict=False))
  assert min(outs) >= -2.0 - 1e-9          # 不會超過 stopAccel
  full = next(i for i, o in enumerate(outs) if o <= -2.0 + 1e-9)
  assert full * DT_CTRL <= 0.95            # 停住後 0.95 s 內到滿保持力（原廠約 1.05 s）


def test_toyota_start_returns_to_pid():
  lc = LongControl(_cp("toyota"))
  lc.update(True, _cs(0.0, 0.0, True), -0.05, True, LIMITS)
  assert lc.update(True, _cs(0.0, 0.0, True), 0.6, False, LIMITS) == 0.6
  assert lc.long_control_state == LongCtrlState.pid


def test_toyota_standstill_flicker_keeps_hold():
  # rlog 7397929a：停住後 standstill 因輪速雜訊短暫掉回 0，不可把保持力重設回 -0.20（車會蠕行往前溜）
  lc = LongControl(_cp("toyota"))
  lc.update(True, _cs(0.1, -0.3, False), -0.2, True, LIMITS)
  held = [lc.update(True, _cs(0.0, 0.0, True), -0.2, True, LIMITS) for _ in range(20)]
  flicker = [lc.update(True, _cs(0.05, 0.6, False), -0.14, True, LIMITS) for _ in range(30)]
  assert flicker[0] < held[-1]                      # 繼續加深，不是跳回 -0.20
  assert all(b <= a for a, b in zip(held + flicker, (held + flicker)[1:], strict=False))
  assert min(flicker) < STOPPING_ROLL_MIN_DECEL - 0.5


def test_toyota_hold_latch_clears_after_leaving_stopping():
  lc = LongControl(_cp("toyota"))
  lc.update(True, _cs(0.0, 0.0, True), -0.2, True, LIMITS)
  assert lc.soft_stop_held
  lc.update(True, _cs(0.0, 0.0, True), 0.6, False, LIMITS)    # 起步 -> pid
  assert not lc.soft_stop_held
  # 下一次停車：滑行段重新跟 a_target
  assert lc.update(True, _cs(0.25, -0.5, False), -0.4, True, LIMITS) == -0.4
