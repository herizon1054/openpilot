"""
Long Blend Mode (LBM) - ported from Candy0707/openpilot (sunnypilot long_blend).

Blends the cruise/MPC accel candidate with the e2e candidate by a ratio
derived from the model's brake-press predictions: the more likely a
brake press, the more weight on e2e. Below LOW_SPEED_VALUE
(higher with the eGPU big model) the ratio is forced to 1 (pure e2e). Replaces the former AEM binary ACC/blended switch.

The on/off switch is the dp_lon_lbm param, read by the planner via DP_LON;
this class does not read Params itself.

2026-12-25 (Lin):
  1. 動態 E2E（OSM）要求 E2E（原本由手機 opview 送，2026-12-29 改成 comma 端判斷）：當幀純 e2e，結束當幀跳回模型算的比例（同 Candy LongBlend，原本結束後經濾波漸退）。
  2. 濾波時間常數 0.5 -> 0.25 s（同 Candy LongBlend）。
  3. 低速強制純 e2e：門檻 30 -> 20 km/h。20 km/h 以上依煞車機率混合，起步後較快跟上前車。
  4. 機率訊號 brakeDisengageProbs [0.2, 0.6] -> brakePressProbs [0.2, 0.4]（同 Candy LongBlend）。
     兩段實車 rlog（紅燈煞停）模型減速時：disengage 平均只有 0.08~0.14（中位數），> 15 km/h 時比例恆為 0，
     e2e 減速完全沒有作用；press 為 0.74~0.76，模型加速時 0.03~0.12，分得開。
     只改第 3 項而不改訊號，20~30 km/h 的紅燈 e2e 減速會消失，兩項必須一起。

2026-12-31 (Lin):
  5. eGPU 大模型真的在算時（modelV2.big），低速純 e2e 的範圍放大：低於 70 km/h 開、高於 80 km/h 關，中間維持原狀態。
     載入中、載入失敗時 modelV2.big 都是 False，維持 20 km/h 的規則。行車中連續 20 幀（1 s）不是大模型才退回，
     短暫中斷不會來回切；這 1 s 內用小模型的 e2e。退回時比例經濾波降回。
  6. eGPU 大模型的煞車機率門檻 [0.2, 0.4] -> [0.15, 0.3]，80 km/h 以上 e2e 較早介入。小模型不變。
     暫定值，還沒有大模型的高速 rlog 可以對：下限只確定高於小模型加速時的 0.03~0.12。代價是高速誤煞也會增加。
"""
import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

LOW_SPEED_VALUE = 20 / 3.6  # m/s (20 km/h); below this, pure e2e
# same with the eGPU big model running, with hysteresis
BIG_MODEL_E2E_ON = 70 / 3.6  # m/s
BIG_MODEL_E2E_OFF = 80 / 3.6  # m/s
BIG_MODEL_LOST_FRAMES = 20  # consecutive small model frames (1 s) before falling back
RATIO_FILTER_RC = 0.25  # s
# brake-press prob mapping to blend ratio
BRAKE_PROB_BP = [0.2, 0.4]
BIG_MODEL_BRAKE_PROB_BP = [0.15, 0.3]
RATIO_VALS = [0.0, 1.0]


class LBM:
  def __init__(self):
    self.blend_ratio = 0.0
    self.big_model_e2e = False
    self.small_model_frames = BIG_MODEL_LOST_FRAMES
    self.ratio_filter = FirstOrderFilter(0.0, RATIO_FILTER_RC, DT_MDL)

  def get_blend(self, v_ego, a_target_cruise, a_target_e2e):
    return float((1 - self.blend_ratio) * a_target_cruise + self.blend_ratio * a_target_e2e)

  def _big_model_running(self, big_model):
    self.small_model_frames = 0 if big_model else min(self.small_model_frames + 1, BIG_MODEL_LOST_FRAMES)
    return self.small_model_frames < BIG_MODEL_LOST_FRAMES

  def _low_speed_e2e(self, v_ego, big_model):
    if not big_model or v_ego > BIG_MODEL_E2E_OFF:
      self.big_model_e2e = False
    elif v_ego < BIG_MODEL_E2E_ON:
      self.big_model_e2e = True
    return self.big_model_e2e or v_ego < LOW_SPEED_VALUE

  def update(self, sm, force_e2e=False, osm_e2e=False):
    """osm_e2e: 動態 E2E（OSM，lon_osm_e2e.py）要求 E2E。當幀純 e2e，結束當幀跳回；濾波器在背景照常更新，不受指令影響。
    force_e2e: 紅綠燈停等 (traffic_stop.wants_e2e)。當幀純 e2e，結束後從 1 經濾波降回，避免交接瞬間突然少煞。"""
    meta = sm['modelV2'].meta
    big_model = self._big_model_running(sm['modelV2'].big)
    brake_probs = meta.disengagePredictions.brakePressProbs
    if len(brake_probs):
      ratio = float(np.interp(sum(brake_probs) / len(brake_probs), BIG_MODEL_BRAKE_PROB_BP if big_model else BRAKE_PROB_BP, RATIO_VALS))
    else:
      ratio = 0.0
    if meta.hardBrakePredicted:
      ratio = 1.0
    if self._low_speed_e2e(sm['carState'].vEgo, big_model):
      ratio = 1.0
    if force_e2e:
      self.ratio_filter.x = 1.0
      ratio = 1.0
    self.ratio_filter.update(ratio)
    self.blend_ratio = 1.0 if osm_e2e else float(self.ratio_filter.x)
