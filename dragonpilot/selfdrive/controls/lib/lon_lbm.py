"""
Long Blend Mode (LBM) - ported from Candy0707/openpilot (sunnypilot long_blend).

Blends the cruise/MPC accel candidate with the e2e candidate by a ratio
derived from the model's brake-disengage predictions: the more likely a
brake disengage, the more weight on e2e. Below LOW_SPEED the ratio is
forced to 1 (pure e2e). Replaces the former AEM binary ACC/blended switch.

The on/off switch is the dp_lon_lbm param, read by the planner via DP_LON;
this class does not read Params itself.
"""
import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

LOW_SPEED_VALUE = 30 * 1000 / 3600  # m/s (30 km/h); below this, pure e2e
# brake-disengage prob mapping to blend ratio
BRAKE_PROB_BP = [0.2, 0.6]
RATIO_VALS = [0.0, 1.0]


class LBM:
  def __init__(self):
    self.blend_ratio = 0.0
    self.ratio_filter = FirstOrderFilter(0.0, 0.5, DT_MDL)

  def get_blend(self, v_ego, a_target_cruise, a_target_e2e):
    return float((1 - self.blend_ratio) * a_target_cruise + self.blend_ratio * a_target_e2e)

  def update(self, sm, force_e2e=False):
    """force_e2e: opview 動態E2E模式-OSM判定要求 E2E (路口 / 號誌 / 測速照相 / 彎道前)。
    2026-12-22 改成和 Candy0707 master-dev (d1149a8) 一樣不稀釋: 收到當幀直接純 e2e
    (Candy 是 get_long_blend 回傳 None、候選改放純 e2e)。
    刻意分歧: 指令結束後從 1 經 0.5 s 濾波降回模型算的比例 (Candy 是當幀跳回), 避免結束瞬間突然少煞。"""
    meta = sm['modelV2'].meta
    brake_probs = meta.disengagePredictions.brakeDisengageProbs
    if len(brake_probs):
      ratio = float(np.interp(sum(brake_probs) / len(brake_probs), BRAKE_PROB_BP, RATIO_VALS))
    else:
      ratio = 0.0
    if meta.hardBrakePredicted:
      ratio = 1.0
    if sm['carState'].vEgo < LOW_SPEED_VALUE:
      ratio = 1.0
    if force_e2e:
      # opview 要 E2E: 不經濾波, 立即純 e2e (不被混合比例稀釋)
      self.ratio_filter.x = 1.0
      ratio = 1.0
    self.ratio_filter.update(ratio)
    self.blend_ratio = float(self.ratio_filter.x)
