"""
dp - Traffic Stop (紅綠燈 / 停止標誌虛擬停止線)，dp1.0_crazy 版

來源：
  A = herizon1054/openpilot dplcc  dragonpilot/selfdrive/controls/lib/traffic_stop.py（9e16f60）
  B = ajouatom/openpilot carrot-wip openpilot/selfdrive/carrot/{traffic_stop.py, carrot_functions.py}（67da04a）

主體沿用 A（cp 狀態機逐行移植 + 必須煞車才給障礙物的鎖存閘門 + 坡頂防護 + M5 航位推算），
再加入 B 的「慢速貼線保持」（stop_hold）與 dp1.0 專屬調整。只輸出一個值給 MPC：
self.obstacle_m（None = 不給），由 long_mpc.py 當第三欄障礙物（不進 radarState）。

與 A / B 的刻意分歧（文件第 12 節）：
  D1 時間基準改用 modelV2.logMonoTime 實際間隔（大模型 eGPU 掉幀時 DT_MDL 不成立）。
  D2 radarState.leadOne.status -> .present（v1.0 cereal 已無 status）。
  D3 進場可行性上限 ENTRY_MAX_DECEL：需要的減速度太大（黃燈 / 太晚偵測）不進入，交給 e2e。
  D4 大模型 <-> 小模型切換（modelV2.big 變化）時清空濾波器，CRUISE 需重新確認；已 STOPPED 不放手。
  D5 modelV2.frameDropPerc 過高時不允許新進場（既有停等照常航位推算）。
  D6 B 的 stop_hold：STOPPING 且車速 < 3 m/s 時，綠燈 / OFF 幀不取消停等（防「離線 2 m 模型突然說走」）。
  D7 不移植 B 的 TrafficStopModelLeadMatcher：v1.0 radard 在 lead_prob > 0.5 就發 vision lead，
     B 需要的「沒有雷達前車但模型看到排隊車」狀況在 dp1.0 幾乎不存在（見文件 3.3）。
  D9 距離平滑改在地面座標、以秒為窗（見 _filter_x）。
  D10 必須煞車閘門改用 MPC 停車幾何（扣 STOP_DISTANCE 與 t_follow*v），見 must_brake()。
  D11 opview 路口先驗（第三階段，A / B 都沒有）：> 50 km/h 進場時，若 opview 在線，要它說前方有路口
      （signal / crossing / rail / junction，或新欄位 jn_m）且距離和模型停止點對得上才進場；opview 不在線 → 只靠模型。
      只擋「新進場」，不取消已經在停的事件；擋下時 e2e 仍在 min() 裡，所以不會少煞車，只是不加 MPC 的煞車。
  D12 滑行 / 輕煞（12-23 Merlin，A / B 都沒有）：opview 說前方有路口「而且」模型規劃減速 / 停車時，煞車點之前先收油；
      依車速與距離算出的減速度大到滑行不夠時改輕煞。輸出 self.coast 與 self.light_brake，由 planner 做成獨立候選（D23）；
      這部分只會多減速，不會讓任何候選少煞。opview 不在線 / 對不上路口 -> 不啟動（例外：已認出靜止前車，見 D15）。見 _update_coast()。
  D13 停車位置一律由模型決定，opview 只確認「前面有路口」（12-23，實車 log + 台灣 OSM 路網）：
      手機只回報最近的號誌；台灣縣市道 / 省道前方有號誌時，約三成在 150 m 內還有下一個號誌路口，最近的路口常常不是要停的
      那個（近的綠燈、下一個紅燈）。所以滑行、輕煞、MPC 都不使用 opview 距離，否則會停在綠燈路口前。
      模型 10 s 後還沒停下時，用模型自己的終點速度補上剩餘距離（最多 MODEL_EXTEND_MAX_M）。
      見 _model_stop()。
  D14 彎道：沿用 A / B 原本的限制（方向盤 >= 50 度、或模型終點左右偏移 >= 5 m 不作動），滑行 / 輕煞也一樣。
  D15 opview 路口的用途 = 擋掉錯誤的停止線，避免誤減速（12-23 Merlin）。沒有路口時不滑行、不輕煞；唯一例外是已認出
      靜止前車（車陣排很長，路口在很遠的前方）：停止點有前車佐證，不是錯誤的停止線。
  D16 前車闖紅燈（12-23）：A / B 都是有前車就不進場，前車搶黃燈時會跟著過線或太晚煞。改成前車還在行進（>= LEAD_RUN_MS）、
      但模型連續 0.5 s 規劃停下（stop_sure）-> 不管前車，照樣停在模型的停止點；前車仍由 MPC 前車障礙物負責。
      前車慢或停住 -> 維持原規則（交給 MPC 跟車）。
  D17 停止點突然縮短（12-23 log 06：132 -> 58 m）：濾波每幀最多追 0.5 m，要好幾秒才跟上，太晚煞。
      模型規劃停下時放寬到 CLOSING_MARGIN_STOP_M（和 opview 是否在線無關）。
  D18 滑行 / 輕煞的車速上限 130 km/h（12-23 Merlin，原本和停等共用 82）；停止線煞停（MPC 虛擬停止線）維持 A / B 的 82。
      82～130 只有滑行 / 輕煞（最多 LIGHT_MAX），偵測距離仍是 200 m，不保證停得住；降到 82 以下才由停止線煞停接手。
  D19 實車回報修正（12-23，福）：
      a) 太遠就滑行：模型只看 10 s，遠處終點還沒停下。啟動判斷改用模型自己的減速度補足剩餘距離（_coast_stop），
         而且離停止點 HOLD_MAX_TIME_S 秒以內、需要的減速度 >= COAST_START_NEED 才收油。
      b) 煞停不舒服：原本降到 15 km/h 就放掉輕煞，會「煞 -> 加速 -> 再煞」。改成一路維持到快停下（COAST_KEEP_KPH），
         而且 LIGHT_NO_INCREASE_KPH 以下只准維持或放鬆。
      c) 離靜止前車太遠：模型停止點已含車距，和前車距離差不多時改用車尾算，不重複扣。
      d) 停車位置微調（distance_adjust_m）對滑行 / 輕煞也生效。
      e) 停住瞬間平順：LIGHT_NO_INCREASE_KPH 以下，MPC 已有停止線或靜止前車時，輕煞依車速逐漸放鬆，交給 MPC 柔停；
         MPC 還沒接手時不放。min() 仍會選較大的煞車，所以不會少煞。
      f) 收尾更接近原版：提前減速過的事件，MPC 停止點照原版套用 cp 距離縮短（COASTED_CP_BLEND = 1）；曾經不套或只套一半。
  D20 停在前車後面的距離忽遠忽近（12-23，實車回報）：
      a) 模型停止點通常在前車車尾後 3～5 m，剛好跨在 A 的 4 m 門檻上：3.9 m 交給前車（停在後方約 6 m），
         4.1 m 繼續用停止線、再扣 7.5 m（停在後方約 12 m）。門檻改 8 m（實車 log 近距離多在 5 m 內）。
      b) 跟著前車一起減速時，模型停止點已含車距，輕煞又扣 LIGHT_MARGIN_M，等於扣兩次。改用前車預計停下的車尾位置算。
  D21 雷達前車短暫消失（12-23 實車 log：靠近靜止前車時常斷 0.1～0.9 s，回來時位置幾乎相同）：原本一消失就改用停止線、
      多停約 6 m。改成 LEAD_HOLD_S 內以最後的位置與車速推算，視同前車還在（只記 LEAD_RUN_MS 以下的慢車）；
      前車原本已連續靜止 LEAD_STILL_S 時，把推算的車尾交給 MPC 當障礙物，煞車不中斷。超過時間 -> 視為真的離開。只影響本模組，不改 radarState。
  D22 每次都很遠就開始煞、40 和 50 km/h 開始的距離一樣（12-23 實車回報）：10 秒 = 40 km/h 的 111 m、50 的 139 m，都比
      實際認得出來的距離（約 80～110 m）遠，所以變成一認出來就煞。改成依車速查表，三段：認出來 -> 不再加速；
      COAST_START_M 內 -> 收油；BRAKE_START_M 內 -> 輕煞（需要的減速度已到 LIGHT_MAX 時不等）。
      雷達說靜止、模型說前車還在走時，也會等到輕煞距離才煞。MPC / e2e 自己要煞時不受影響。
  D23 滑行 / 輕煞改成 planner 的獨立候選（12-23，其他作者建議）：原本壓低 self.a_cruise，但它是跨幀狀態，輕煞放開後仍為負值，
      車速 < 0.3 m/s 時 cruise_should_stop 會多成立約 0.7 s，MPC / e2e 都不想停也會停住。獨立候選不發 should_stop。
  D24 收油 / 輕煞改成 9 秒以內（12-23 Merlin，10 -> 7 -> 9 秒）；10 秒以內只先不加速，否則會朝靜止前車加速、之後重煞
      （log 016：30 -> 39 km/h，最小車距 5.8 -> 3.7 m）。
  D8 不移植 A 的 v_target 第二層（dp1.0 沒有 targets 字典）。cruise_v_limit 只算出來寫 log，
     不接 v_cruise（ACM 會把調低的 v_cruise 當超速改滑行，見文件 5.4）。
"""
from collections import deque

import numpy as np

# 與 long_mpc.STOP_DISTANCE 相同（這裡只用於可行性估算與 log，不改 MPC 本身）
MPC_STOP_DISTANCE = 6.0
DT_NOMINAL = 0.05            # = DT_MDL；大模型掉幀時實際間隔會更長
DT_MIN, DT_MAX = 0.02, 0.25  # logMonoTime 間隔夾住範圍（重播跳幀 / 暫停時不暴衝）

CRUISE, STOPPING, STOPPED = 0, 1, 2
OFF, RED, GREEN = 0, 1, 2

# ── 沿用 A（= cp）的常數 ──────────────────────────────────────────
ENTRY_STEERING_LIMIT_DEG = 50.0
DIST_RATIO_SPEED_BP_KPH = (0.0, 100.0)
DIST_RATIO = (1.0, 0.7)
DIST_FADE_BP_M = (0.0, 50.0)
STOPPED_SPEED_MS = 0.3
STOPPED_GRACE_S = 0.5
GREEN_CONFIRM_S = 0.2
GAS_SUPPRESS_S = 10.0
RECALIBRATE_MIN_DISTANCE_M = 10.0
CANCEL_LEAD_MARGIN_M = 8.0           # D20：停止點離前車車尾這麼近以內 = 停在這台車後面，交給 MPC 前車（A 是 4.0，B 是 2.0）
MEDIAN_WINDOW = 3
MOVING_AVG_S = 0.75                  # = cp 的 15 幀 @ 20 Hz，改成秒（D9）
MODEL_V_WINDOW = 10
RATE_LIMIT_CLOSING_MARGIN_M = 0.5
CLOSING_MARGIN_STOP_M = 3.0          # D17：模型規劃停下（終點車速 < STOP_SURE_MS）時，每幀可多縮短的距離
STOP_SIGN_MAX_SPEED_KPH = 82.0       # 停止線煞停的車速上限（滑行 / 輕煞另用 COAST_MAX_KPH）
STOP_SIGN_DETECT_DIST_BP_KPH = (60.0, 80.0)
STOP_SIGN_DETECT_DIST_M = (120.0, 150.0)
STOP_SIGN_LATERAL_TOLERANCE_M = 5.0
CAMERA_TO_FRONT_M = -1.5             # A / B 預設相同（B: TrafficStopDistanceAdjust -150）
RELEASE_BRAKE_MPS2 = 1.6             # A：必須以此減速才停得住時才把障礙物交給 MPC，之後鎖存
CREST_GRADE_THRESHOLD = 0.015        # A 坡頂防護
CREST_HOLD_S = 4.0
CREST_MIN_SPEED_KPH = 30.0
UPHILL_CONFIRM_S = 0.5

# ── dp1.0 新增 ─────────────────────────────────────────────────────
ENTRY_MAX_DECEL = 3.0                # D3：進場時估算需要的減速度上限（m/s^2）
STOP_HOLD_SPEED_MS = 3.0             # D6：B 的 stop_hold 速度
STOP_HOLD_TRACK_GAIN = 0.1           # D6：B 的 hold 期間追蹤增益（只追「模型仍在規劃停車」的幀）
GATE_MPC_GEOMETRY = True            # D10：閘門扣掉 MPC 的 6 m 與 t_follow*v
GATE_T_FOLLOW = 1.45                 # dp1.0 standard personality 的 T_FOLLOW
OPVIEW_GATE_MIN_KPH = 50.0           # D11：這個車速以上才看 opview（12-22 Merlin：40 -> 50）
OPVIEW_FRESH_S = 2.0                 # D11：手機每 0.5 s 送一次，2 s 沒收到 = opview 不在線 -> 只靠模型
OPVIEW_KINDS = ("signal", "crossing", "junction", "rail")  # D11：都算「路口」（rail = 平交道）
OPVIEW_MAX_M = 300.0                 # D11：手機只找前方 300 m
OPVIEW_MATCH_BEFORE_M = 30.0         # D11：剛通過的路口（GPS 誤差）仍算
ALLEY_BEFORE_M = 15.0                # v8：沒號誌的路口最多比停止點近這麼多才算（路口點通常在停止點之後）
OPVIEW_MATCH_AFTER_M = 150.0         # D11：路口點可以比模型停止點遠這麼多（GPS 誤差 + 路口前排隊的靜止車；原本 70 m 會在車陣長時擋掉停等）
GATE_OFF, GATE_STALE, GATE_MATCH, GATE_BLOCK = 0, 1, 2, 3
FRAME_DROP_MAX = 0.2                 # D5：modelV2.frameDropPerc 是百分比，見 update() 換算
COAST_DETECT_MAX_M = 200.0           # D12：滑行用的模型停止點上限（比進場的 120～150 m 遠；誤判代價只是少給油）
COAST_START_KPH = 20.0               # D12：低於這個車速不啟動（避免離停止線還遠就慢到爬行）
COAST_MAX_KPH = 130.0                # D18：滑行 / 輕煞的車速上限（停止線煞停仍是 82）
COAST_KEEP_KPH = 1.0                 # D19b：滑行 / 輕煞維持到這個車速（原 15，中途放掉會先加速再重煞）
HOLD_MAX_TIME_S = 10.0               # D19a：離停止點這麼多秒以內就先不再加速（不減速）
COAST_MAX_TIME_S = 9.0               # D24：這麼多秒以內才收油 / 輕煞；和 D22 的距離表取較近的
COAST_START_NEED = 0.5               # D19a：而且需要的減速度到這裡才啟動（已經夠慢就不管）
COAST_EXTEND_MAX_M = 60.0            # D19a：模型 10 s 終點還沒停下時，最多補這麼多
MODEL_HORIZON_S = 10.0               # 模型軌跡長度
LIGHT_NO_INCREASE_KPH = 12.0         # D19b：低於這個車速，輕煞只准維持或放鬆
COASTED_CP_BLEND = 1.0               # D19f：提前減速後，MPC 停止點套用 cp 縮短的比例。1 = 完全照原版（停較遠、收尾較長），0.5 = 折衷，0 = 不套
LIGHT_FADE_GAIN = 0.75               # D19e：低速放鬆速度 = GAIN * a^2 / v，煞車在停住時剛好放完
LIGHT_FADE_MIN = 0.12                # D19e：最慢的放鬆速度（m/s^3）
LIGHT_FADE_END = 0.3                 # D19e：放鬆到這裡就結束，由 MPC 柔停接手（等於平路滑行，再低會被滑行壓住）
# D22：依車速決定離停止點 / 前車車尾多遠才開始（m）。要更近才動作就把數字改小
START_BP_KPH =  (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)
COAST_START_M = (35.0, 55.0, 80.0, 110.0, 145.0, 180.0, 200.0)   # 收油；更遠只維持車速、不加速
BRAKE_START_M = (22.0, 37.0, 59.0, 88.0, 124.0, 165.0, 200.0)    # 輕煞；約等於需要 1.2 m/s^2 的距離
LEAD_HOLD_S = 1.0                    # D21：雷達前車短暫消失時，繼續記住這麼久
LEAD_STILL_S = 0.5                   # D21：前車要先連續靜止這麼久，消失時才交給 MPC（擋雷達閃一下的假目標）
LEAD_STOP_DECEL = 1.5                # D20：估還在減速的前車會停在哪裡
LEAD_GAP_MATCH_M = 12.0              # D19c：模型停止點在前車車尾前這個距離內 = 停在這台車後面
COAST_MODEL_V_RATIO = 0.9            # D12：模型 10 s 後車速 < 現在的 90% = 規劃減速 -> 可滑行
LIGHT_MODEL_V_RATIO = 0.8            # D12：模型 10 s 後車速 < 現在的 80% -> 可輕煞（v8：原 70%，log 06 太晚）
COAST_RELEASE_V_RATIO = 0.95         # D12：回到 95% 以上 = 不減速了（綠燈）-> 恢復
LIGHT_START = 0.6                    # D12：需要的減速度到這裡 -> 由滑行改輕煞（67 km/h 約 300 m、50 約 170 m、30 約 65 m）
LIGHT_STOP = 0.4                     # D12：低於這裡 -> 回到滑行
HOLD_NEED = 0.3                      # D12：需要的減速度低於這裡 -> 已經夠慢，維持車速（不加速也不再掉速），避免離線很遠就爬行
LIGHT_MAX = 1.5                      # D12：輕煞上限（m/s^2），再多由 MPC / e2e 負責
COAST_LEAD_MAX_MS = 2.0              # D12：前車車速低於此 = 路口前的靜止車陣 -> 一樣提前滑行 / 輕煞；較快的前車交給 MPC
LIGHT_MARGIN_M = 8.0                 # D12：停在停止線前（和 MPC 的 6 m + 相機到車頭 1.5 m 一致）
MODEL_EXTEND_DECEL = 1.5             # D13：估模型終點之後剩餘距離用的減速度（偏大 = 保守）
MODEL_EXTEND_MAX_M = 15.0            # D13：最多補這麼多
MODEL_STOP_CONFIRM_MS = 1.5          # D13：模型終點速度低於此 = 真的規劃停下，x_end 可信
STOP_SURE_MS = 3.0                   # D16：模型終點速度低於此
STOP_SURE_S = 0.5                    # D16：連續這麼久才算確定要停
LEAD_RUN_MS = 20.0 / 3.6             # D16：前車這個車速以上 = 行進中（低於此 = 車陣 / 跟停，交給 MPC）
COAST_ON_S = 0.3                     # D12：條件連續成立才收油
COAST_OFF_S = 0.5                    # D12：條件連續不成立才恢復（踩油門立即恢復）
MODEL_SWITCH_RECONFIRM_S = 1.0       # D4：模型切換後 CRUISE 進場前需要重新累積的時間


def entry_allowed_by_steer(steering_angle_deg: float) -> bool:
  return abs(steering_angle_deg) < ENTRY_STEERING_LIMIT_DEG


def virtual_stop_distance(model_distance: float, ref_speed_kph: float) -> float:
  ratio = np.interp(ref_speed_kph, DIST_RATIO_SPEED_BP_KPH, DIST_RATIO)
  applied = np.interp(model_distance, DIST_FADE_BP_M, [1.0, ratio])
  return max(0.0, float(model_distance * applied))


def required_decel(v_ego: float, obstacle_m: float) -> float:
  """以 MPC 的停車語意估算：最終停在 obstacle - STOP_DISTANCE。只用於進場判斷與 log。"""
  room = max(obstacle_m - MPC_STOP_DISTANCE, 0.5)
  return v_ego ** 2 / (2.0 * room)


def must_brake(v_ego: float, stop_dist: float) -> bool:
  """D10：以 dp1.0 MPC 的停車幾何判斷「必須煞車點」。
  A（dplcc）用 sqrt(2*1.6*(d-1)) < v，沒扣 MPC 的 STOP_DISTANCE(6 m) 與 t_follow*v，障礙物給得太晚，
  真 acados 模擬峰值減速 -2.2～-2.6 m/s^2；扣掉後 30～50 km/h 降到 -1.4～-1.6，停車位置不變（文件 11.2）。
  GATE_MPC_GEOMETRY=False 可回到 A 原版。"""
  if stop_dist >= 300.0:
    return False
  if not GATE_MPC_GEOMETRY:
    return (2.0 * RELEASE_BRAKE_MPS2 * max(stop_dist - 1.0, 0.0)) ** 0.5 < v_ego
  room = stop_dist - MPC_STOP_DISTANCE - GATE_T_FOLLOW * v_ego
  return room <= 0.0 or (2.0 * RELEASE_BRAKE_MPS2 * room) ** 0.5 < v_ego


def opview_nodes_from_record(rec, now: float, v_ego: float) -> tuple[float | None, list[tuple[str, float]]]:
  """D11：把 ExpCommandReader.last 轉成 (資料年齡秒, [(種類, 現在距離 m), ...])。rec 是 None / 格式不對 -> (None, [])。
  距離以 comma 收到時間 t 起算，用本車車速往前推（手機約 0.5 s 送一次）。"""
  if not isinstance(rec, dict) or not isinstance(rec.get("t"), (int, float)):
    return None, []
  age = max(0.0, float(now) - float(rec["t"]))
  moved = v_ego * age
  nodes: list[tuple[str, float]] = []
  kind, sig_m = rec.get("kind"), rec.get("sig_m")
  if isinstance(kind, str) and isinstance(sig_m, (int, float)):
    nodes.append((kind, float(sig_m) - moved))
  jn_m = rec.get("jn_m")   # 新欄位：前方最近「沒標號誌」的路口（手機端要另外加，見文件 16.3）
  if isinstance(jn_m, (int, float)):
    nodes.append(("junction", float(jn_m) - moved))
  return age, nodes


def _alley_before_stop(kind: str, d: float, stop_x: float) -> bool:
  """v8：沒號誌的路口在停止點之前 = 只是路過的巷口，不能佐證停止線（log 053：空路上 61～67 m 的巷口、停止點 104 m -> 誤煞）。
  有號誌的不受限：近的綠燈、下一個紅燈時，手機只回報近的。"""
  return kind == "junction" and d < stop_x - ALLEY_BEFORE_M


def match_opview_node(stop_x: float, nodes) -> float | None:
  """模型停止點之前或附近的最近路口（m）；沒有 -> None。D11 進場用。"""
  best = None
  for kind, d in nodes:
    if kind not in OPVIEW_KINDS or not (-OPVIEW_MATCH_BEFORE_M <= d <= OPVIEW_MAX_M) or _alley_before_stop(kind, d, stop_x):
      continue
    # 停止點之前有路口也算：手機只回報最近的路口，近的綠燈、下一個紅燈時要停的是後面那個
    if d <= stop_x + OPVIEW_MATCH_AFTER_M and (best is None or d < best):
      best = d
  return best


def approach_candidate(prev: float | None, accel: float | None, a_cruise: float, a_target_prev: float, jerk: float, dt: float) -> float | None:
  """D23：滑行 / 輕煞的獨立候選。accel = 想要的加速度，None = 已結束。上升、下降都以巡航的 jerk 漸進；
  結束後漸進放開，追上巡航候選就退出（回傳 None）。不更動 a_cruise。"""
  if accel is None and prev is None:
    return None
  if prev is None:
    prev = min(a_cruise, a_target_prev)
  target = a_cruise if accel is None else min(accel, a_cruise)
  out = float(np.clip(target, min(prev, a_target_prev) - jerk * dt, prev + jerk * dt))
  return None if accel is None and out >= a_cruise else out


def opview_gate(v_ego: float, stop_x: float, age_s: float | None, nodes) -> tuple[int, float | None]:
  """D11：回傳 (GATE_*, 對上的路口距離)。GATE_BLOCK 才擋進場。"""
  if v_ego * 3.6 <= OPVIEW_GATE_MIN_KPH:
    return GATE_OFF, None
  if age_s is None or age_s > OPVIEW_FRESH_S:
    return GATE_STALE, None
  best = match_opview_node(stop_x, nodes)
  return (GATE_MATCH, best) if best is not None else (GATE_BLOCK, None)


class TrafficStop:
  """每個 modelV2 呼叫一次 update()。不讀 Params；開關與距離微調由 planner 傳入。"""

  def __init__(self):
    self.state = CRUISE
    self.obstacle_m: float | None = None      # 給 MPC（閘門後）
    self.stop_dist_m: float | None = None     # 不受閘門影響（log / UI）
    self.cruise_v_limit: float | None = None  # D8：可選巡航上限
    self.traffic_state = OFF
    self.reason = "init"
    self._reset_filters()
    self._reset_event()
    self.gas_suppress_t = 0.0
    self.uphill_hold_t = 0.0
    self.reconfirm_t = 0.0
    self.last_mono = None
    self.last_big = None
    self.ahead_grade = 0.0
    self.opview_gate = GATE_OFF
    self.opview_node_m: float | None = None
    self.model_v = 0.0
    self._sure_t = 0.0
    self._coast_sure_t = 0.0
    self._reset_coast()
    self.coast_gas_t = 0.0
    self._lead_mem: list[float] | None = None  # D21：[車尾距離, 車速, 消失多久]
    self._lead_still_t = 0.0

  # ── 內部 ──
  def _reset_coast(self):
    self.coast = False                        # D12：True = 收油（滑行或輕煞階段）
    self.light_brake: float | None = None     # D12：輕煞的目標加速度（負值）；None = 只滑行
    self.hold_speed = False                   # D12：已經夠慢，維持車速
    self.coast_node_m: float | None = None    # 啟動時對上的路口距離（log）
    self._coast_on_t = 0.0
    self._coast_off_t = 0.0
    self._strong_t = 0.0

  @staticmethod
  def _opview_junction(x_end, model_v, opview) -> tuple[bool, float | None]:
    """D12：回傳 (opview 在線, 前方最近的路口距離)。只確認「停止點之前或附近有路口」，距離不拿來算煞車（D13）。"""
    age, nodes = opview if opview is not None else (None, [])
    if age is None or age > OPVIEW_FRESH_S:
      return False, None
    # 模型 10 s 後還沒停下時，停止點在 x_end 之後，路口可以再遠一點
    far = min(OPVIEW_MAX_M, x_end + OPVIEW_MATCH_AFTER_M + model_v ** 2 / (2.0 * 0.8))
    return True, min((d for k, d in nodes if k in OPVIEW_KINDS and 0.0 < d <= far and not _alley_before_stop(k, d, x_end)), default=None)

  @property
  def stop_sure(self) -> bool:
    return self._sure_t >= STOP_SURE_S

  def _model_stop(self) -> float:
    """D13：模型的停止點。10 s 後還有速度 = 還沒停下，用終點速度估剩餘距離。"""
    if self.model_v < MODEL_STOP_CONFIRM_MS:
      return self.x_rl
    return self.x_rl + min(self.model_v ** 2 / (2.0 * MODEL_EXTEND_DECEL), MODEL_EXTEND_MAX_M)

  def _coast_stop(self, v0: float) -> float:
    """D19a：滑行 / 輕煞用的停止點。以模型自己規劃的平均減速度，補上 10 s 終點之後的剩餘距離。"""
    if self.model_v < MODEL_STOP_CONFIRM_MS:
      return self.x_rl
    decel = max((v0 - self.model_v) / MODEL_HORIZON_S, 0.1)
    return max(self._model_stop(), self.x_rl + min(self.model_v ** 2 / (2.0 * decel), COAST_EXTEND_MAX_M))

  def _event_distance(self, ref_kph: float) -> float:
    # cp 的車速縮短比例（最多 30%）讓煞車提早、收尾變柔；已經提前滑行 / 輕煞的事件只套一部分（D19f），避免重複提早、突然重煞。
    # 整個事件固定，不中途切換
    self._coasted = self._coasted or self.coast
    cp = virtual_stop_distance(self.x_rl, ref_kph)
    return COASTED_CP_BLEND * cp + (1.0 - COASTED_CP_BLEND) * self._model_stop() if self._coasted else cp

  def _update_coast(self, *, v_traj, x_end, y_end, d_rel, v_ego, gas, entry_ok, opview, dt,
                    lead_v: float | None = None, distance_adjust_m: float = 0.0):
    """D12：路口（opview）+ 停止線（模型規劃減速 / 停車）-> 依車速與距離滑行或輕煞。
    需要的減速度 v^2 / (2 * 剩餘距離) 小於 LIGHT_START -> 滑行；以上 -> 以該減速度等減速輕煞（最多 LIGHT_MAX）；小於 HOLD_NEED -> 維持車速。"""
    self.coast_gas_t = GAS_SUPPRESS_S if (gas and self.coast) else max(0.0, self.coast_gas_t - dt)
    online, node = self._opview_junction(x_end, self.model_v, opview)
    v_kph = v_ego * 3.6
    if (gas or self.coast_gas_t > 0.0 or v_kph >= COAST_MAX_KPH or
        v_kph < (COAST_KEEP_KPH if self.coast else COAST_START_KPH)):
      self._reset_coast()
      return

    # 不看 _classify 的 GREEN：x_end 超過進場距離時，它會把「規劃減速中」也判成 GREEN（終點速度 > 5 m/s）
    ratio = self.model_v / max(v_traj[0], 1.0)
    in_range = x_end < COAST_DETECT_MAX_M and abs(y_end) < STOP_SIGN_LATERAL_TOLERANCE_M
    # 有前車時：靜止車陣 -> 可啟動（停止點以車尾為上限，見下）；行進中的前車 -> 模型確定要停才啟動，否則由 MPC 跟車
    lead_stopped = lead_v is not None and lead_v < COAST_LEAD_MAX_MS
    in_path = in_range and (lead_v is None or lead_stopped or (lead_v >= LEAD_RUN_MS and self._coast_sure_t >= STOP_SURE_S))   # D16
    slowing = in_path and ratio < COAST_MODEL_V_RATIO
    strong = in_range and (self.model_v < 3.0 or ratio < LIGHT_MODEL_V_RATIO)
    self._strong_t = self._strong_t + dt if strong else 0.0

    confirmed = node is not None or lead_stopped     # D15：停止線要有佐證：前方有路口，或已認出靜止前車
    stop = self._coast_stop(v_traj[0])
    if lead_stopped:
      if stop > d_rel - LEAD_GAP_MATCH_M:   # D19c
        stop = d_rel
    elif lead_v is not None:                # D20：前車還在減速，用它預計停下的車尾位置
      tail = d_rel + lead_v ** 2 / (2.0 * LEAD_STOP_DECEL)
      if stop < tail < stop + LEAD_GAP_MATCH_M:
        stop = tail
    need = v_ego ** 2 / (2.0 * max(stop - LIGHT_MARGIN_M - distance_adjust_m, 1.0))
    if not self.coast:
      near = stop < v_ego * HOLD_MAX_TIME_S and need >= COAST_START_NEED     # D19a
      self._coast_on_t = self._coast_on_t + dt if (slowing and confirmed and entry_ok and near) else 0.0
      if self._coast_on_t < COAST_ON_S:
        return
      self.coast, self.coast_node_m, self._coast_off_t = True, node, 0.0
    # opview 短暫斷線不影響；模型打算恢復車速 -> 結束；opview 在線但前方沒路口、而且模型沒有明確要停 -> 結束
    # 途中認出前車（排隊的靜止車）也不放掉，MPC 前車煞車會在 min() 裡接手
    keep = in_range and ratio < COAST_RELEASE_V_RATIO and (confirmed or not online or strong)
    self._coast_off_t = 0.0 if keep else self._coast_off_t + dt
    if self._coast_off_t >= COAST_OFF_S:
      self._reset_coast()
      return

    if v_kph < LIGHT_NO_INCREASE_KPH and (lead_stopped or self.obstacle_m is not None):   # D19e
      self.hold_speed = False
      if self.light_brake is not None:
        self.light_brake += max(LIGHT_FADE_GAIN * self.light_brake ** 2 / max(v_ego, 0.3), LIGHT_FADE_MIN) * dt
      if self.light_brake is None or self.light_brake >= -LIGHT_FADE_END:
        self._reset_coast()
      return
    in_time = stop < v_ego * COAST_MAX_TIME_S                                           # D24
    far = not (in_time and stop < np.interp(v_kph, START_BP_KPH, COAST_START_M)) and need < LIGHT_MAX     # D22
    self.hold_speed = need < HOLD_NEED or (far and self.light_brake is None)
    if self.light_brake is None:
      near = (in_time and stop < np.interp(v_kph, START_BP_KPH, BRAKE_START_M)) or need >= LIGHT_MAX   # D22
      if near and need >= LIGHT_START and self._strong_t >= COAST_ON_S:   # 煞車要模型明確規劃停車；滑行只要規劃減速
        self.light_brake = -min(need, LIGHT_MAX)
    elif v_kph < LIGHT_NO_INCREASE_KPH:                    # D19b
      self.light_brake = max(self.light_brake, -min(need, LIGHT_MAX))
    elif need < LIGHT_STOP:
      self.light_brake = None
    else:
      self.light_brake = -min(need, LIGHT_MAX)

  def _reset_filters(self):
    self._median: deque = deque(maxlen=MEDIAN_WINDOW)
    self._avg: deque = deque()
    self.odo = 0.0
    self._model_v: deque = deque(maxlen=MODEL_V_WINDOW)
    self.x_raw = 0.0
    self.x_rl = 0.0
    self.stop_t = 0.0
    self.start_t = 0.0

  def _reset_event(self):
    self.state = CRUISE
    self.actual_stop_distance = 0.0
    self.ref_speed_kph = 0.0
    self.grace_t = 0.0
    self.latched = False
    self._coasted = False
    self._last_base = 0.0
    self.obstacle_m = None
    self.stop_dist_m = None
    self.cruise_v_limit = None

  def _filter_x(self, raw_x: float, v_ego: float, dt: float):
    """D9：median(3) -> 平均(0.75 s) 改在「地面座標」做（樣本 = 模型距離 + 本車里程）。
    cp/A 在相對座標以幀數平均，車在移動時平均值落後約 0.35 s * v（50 km/h 約 5 m），
    而且落後量隨模型頻率變（大模型掉幀時更大）。地面座標平均與頻率、車速都無關。"""
    self.odo += v_ego * dt
    self._median.append(raw_x + self.odo)
    self._avg.append((float(np.median(self._median)), dt))
    while len(self._avg) > 1 and sum(d for _, d in list(self._avg)[1:]) > MOVING_AVG_S - 1e-6:
      self._avg.popleft()
    self.x_raw = float(np.mean([g for g, _ in self._avg])) - self.odo
    max_step = v_ego * dt + (CLOSING_MARGIN_STOP_M if self.model_v < STOP_SURE_MS else RATE_LIMIT_CLOSING_MARGIN_M)   # D17
    self.x_rl = max(self.x_raw, self.x_rl - max_step) if self.x_raw < self.x_rl else self.x_raw

  def _classify(self, v_traj, v_ego, a_ego, v_cruise, x_end, y_end, d_rel, dt):
    """A / B 的 check_model_stopping，計數改成秒。"""
    v_kph = v_ego * 3.6
    self._model_v.append(v_traj[-1])
    model_v = sum(self._model_v) / len(self._model_v)
    self.model_v = model_v
    start_sign = model_v > 5.0 or model_v > (v_traj[0] + 2)
    if v_kph < 1.0:
      stop_sign = x_end < 20.0 and model_v < 10.0
    elif v_kph < STOP_SIGN_MAX_SPEED_KPH:
      max_dist = np.interp(v_traj[0] * 3.6, STOP_SIGN_DETECT_DIST_BP_KPH, STOP_SIGN_DETECT_DIST_M)
      stop_sign = (x_end < d_rel - 3.0 and x_end < max_dist and
                   (model_v < 3.0 or model_v < v_traj[0] * 0.7) and abs(y_end) < STOP_SIGN_LATERAL_TOLERANCE_M)
      if v_cruise != 0 and self.state == CRUISE and a_ego < -1.0 and not self.coast:   # 自己輕煞造成的減速不算
        stop_sign = False
    else:
      stop_sign = False
    self.stop_t = self.stop_t + dt if stop_sign else 0.0
    self.start_t = self.start_t + dt if (start_sign and not stop_sign) else 0.0
    if self.stop_t > 0.0:
      return RED
    if self.start_t > GREEN_CONFIRM_S:
      return GREEN
    return OFF

  # ── 主流程 ──
  def update(self, *, enabled: bool, model, car_state, lead_one, v_ego: float, a_ego: float,
             v_cruise: float, distance_adjust_m: float = 0.0, mono_time: int | None = None,
             opview: tuple[float | None, list] | None = None):
    """opview：None = 路口先驗關閉；否則是 opview_nodes_from_record() 的結果。"""
    # D1 時間基準
    if mono_time is None or self.last_mono is None:
      dt = DT_NOMINAL
    else:
      dt = float(np.clip((mono_time - self.last_mono) * 1e-9, DT_MIN, DT_MAX))
    self.last_mono = mono_time

    if not enabled:
      self._reset_event()
      self._reset_coast()
      self._lead_mem = None
      self._lead_still_t = 0.0
      self.reason = "disabled"
      return

    x = model.position.x
    y = model.position.y
    vx = model.velocity.x
    if len(x) < 2 or len(vx) == 0 or len(y) == 0:
      # 模型輸出缺損：不新進場；既有事件以航位推算維持（同 A 的 M5 精神）
      self._dead_reckon(v_ego, dt)
      self._reset_coast()
      self.reason = "model_invalid"
      return

    # D4 模型切換（大 <-> 小）
    big = bool(getattr(model, "big", False))
    if self.last_big is not None and big != self.last_big:
      self._reset_filters()
      self.reconfirm_t = MODEL_SWITCH_RECONFIRM_S
      # 已在 STOPPING / STOPPED：保留停止線（actual_stop_distance 航位推算），不要求新模型立刻同意
    self.last_big = big
    self.reconfirm_t = max(0.0, self.reconfirm_t - dt)

    # 坡頂防護（A）
    z = getattr(model.position, "z", ())
    self.ahead_grade = (z[-1] - z[0]) / max(x[-1], 1.0) if len(z) == len(x) else 0.0
    if self.ahead_grade > CREST_GRADE_THRESHOLD:
      self.uphill_hold_t = CREST_HOLD_S
    else:
      self.uphill_hold_t = max(0.0, self.uphill_hold_t - dt)

    lead_present = bool(lead_one.present)        # D2
    d_rel = lead_one.dRel if lead_present else 1000.0

    self._filter_x(x[-2], v_ego, dt)
    lead_v = float(getattr(lead_one, "vLead", 0.0)) if lead_present else None
    lead_held = False                            # D21
    if lead_present:
      self._lead_mem = [d_rel, lead_v, 0.0]
    elif self._lead_mem is not None:
      mem_d, mem_v, mem_t = self._lead_mem
      mem_d, mem_t = mem_d + (max(mem_v, 0.0) - v_ego) * dt, mem_t + dt
      if mem_t <= LEAD_HOLD_S and mem_d > 0.0 and mem_v < LEAD_RUN_MS:   # 行進中的前車不記
        self._lead_mem = [mem_d, mem_v, mem_t]
        lead_present = lead_held = True
        d_rel, lead_v = mem_d, mem_v
      else:
        self._lead_mem = None
    if not lead_held:                            # 靜止時間只算真的看到的
      self._lead_still_t = self._lead_still_t + dt if lead_v is not None and lead_v < COAST_LEAD_MAX_MS else 0.0
    lead_running = lead_v is not None and lead_v >= LEAD_RUN_MS              # D16
    ts = self._classify(vx, v_ego, a_ego, v_cruise, x[-1], y[-1], 1000.0 if lead_running else d_rel, dt)
    self.traffic_state = ts
    sure = (self.model_v < STOP_SURE_MS and x[-1] < COAST_DETECT_MAX_M and
            abs(y[-1]) < STOP_SIGN_LATERAL_TOLERANCE_M)
    self._coast_sure_t = self._coast_sure_t + dt if sure else 0.0           # D16：滑行 / 輕煞用（到 COAST_MAX_KPH）
    self._sure_t = self._sure_t + dt if (sure and v_ego * 3.6 < STOP_SIGN_MAX_SPEED_KPH) else 0.0   # D16：停等用

    gas = bool(car_state.gasPressed)
    if gas and self.state == STOPPING:
      self.gas_suppress_t = GAS_SUPPRESS_S
    else:
      self.gas_suppress_t = max(0.0, self.gas_suppress_t - dt)

    lead_cancels = lead_present and (d_rel - self.x_raw) < CANCEL_LEAD_MARGIN_M and not (lead_running and ts == RED)
    stop_hold = self.state == STOPPING and v_ego < STOP_HOLD_SPEED_MS   # D6

    frame_drop = float(getattr(model, "frameDropPerc", 0.0)) / 100.0

    uphill = self.uphill_hold_t > 0.0
    crest_ok = (not uphill) or (v_ego * 3.6 <= CREST_MIN_SPEED_KPH and self.stop_t >= UPHILL_CONFIRM_S)
    self._update_coast(v_traj=vx, x_end=x[-1], y_end=y[-1], d_rel=d_rel, v_ego=v_ego, gas=gas, opview=opview, dt=dt,
                       lead_v=lead_v, distance_adjust_m=distance_adjust_m,
                       entry_ok=(crest_ok and entry_allowed_by_steer(car_state.steeringAngleDeg) and
                                 self.gas_suppress_t == 0.0 and self.reconfirm_t == 0.0 and frame_drop <= FRAME_DROP_MAX))
    if self.state == CRUISE:
      lead_ok = not lead_present or (lead_running and self.stop_sure)       # D16
      if (lead_ok and ts == RED and entry_allowed_by_steer(car_state.steeringAngleDeg) and
          self.gas_suppress_t == 0.0 and crest_ok and self.reconfirm_t == 0.0 and frame_drop <= FRAME_DROP_MAX):
        ref = max(0.0, v_ego * 3.6)
        cand = self._event_distance(ref)
        obstacle = max(0.0, cand + CAMERA_TO_FRONT_M - distance_adjust_m)
        if opview is not None:
          self.opview_gate, self.opview_node_m = opview_gate(v_ego, self.x_rl, *opview)
        else:
          self.opview_gate, self.opview_node_m = GATE_OFF, None
        if self.opview_gate == GATE_BLOCK:                         # D11
          self.reason = "opview_no_junction"
        elif required_decel(v_ego, obstacle) <= ENTRY_MAX_DECEL:     # D3
          self.state = STOPPING
          self.latched = False
          self.ref_speed_kph = ref
          self.actual_stop_distance = cand
          self.reason = "enter"
        else:
          self.reason = "entry_too_late"
    elif self.state == STOPPING:
      if gas:
        self._to_cruise("gas")
      elif lead_cancels:
        self._to_cruise("lead")
      elif ts == GREEN and not stop_hold:
        self._to_cruise("green")
      else:
        self.ref_speed_kph = max(self.ref_speed_kph, v_ego * 3.6)
        cand = self._event_distance(self.ref_speed_kph)
        if stop_hold:
          # B：只追「模型仍在規劃停車」的幀，綠燈/OFF 幀照航位推算
          if self.actual_stop_distance > RECALIBRATE_MIN_DISTANCE_M and vx[-1] < max(3.0, vx[0] * 0.7):
            self.actual_stop_distance += STOP_HOLD_TRACK_GAIN * (cand - self.actual_stop_distance)
        elif ts == RED and cand > RECALIBRATE_MIN_DISTANCE_M:
          self.actual_stop_distance = cand
        if v_ego < STOPPED_SPEED_MS:
          self.state = STOPPED
          self.grace_t = STOPPED_GRACE_S
          self.reason = "stopped"
    elif self.state == STOPPED:
      if gas:
        self._to_cruise("gas")
      elif lead_cancels:
        self._to_cruise("lead")
      else:
        if self.grace_t == 0.0 and ts == GREEN and not car_state.leftBlinker:
          self._to_cruise("green")
        self.grace_t = max(0.0, self.grace_t - dt)

    if self.state == CRUISE:
      hold = lead_held and self._lead_still_t >= LEAD_STILL_S and not gas     # D21：靜止前車短暫消失，MPC 照原位置煞
      self.obstacle_m = d_rel if hold else None
      self.stop_dist_m = None
      self.cruise_v_limit = None
      return

    # 停止線固定在地面：每幀以車速航位推算（A / B 相同）
    self.actual_stop_distance = max(0.0, self.actual_stop_distance - v_ego * dt)
    if self.actual_stop_distance > 0.0:
      base = self.actual_stop_distance
    elif ts == RED:
      # A / B：推算距離用完但模型仍判紅燈 -> 改用模型距離（推算偏短時讓車慢慢貼到模型停止點）
      base = virtual_stop_distance(self.x_rl, self.ref_speed_kph)
    else:
      base = max(0.0, self._last_base - v_ego * dt)
    self._last_base = base
    stop_dist = max(0.0, base + CAMERA_TO_FRONT_M - distance_adjust_m)
    self.stop_dist_m = stop_dist

    if self.state == STOPPING and not self.latched and must_brake(v_ego, stop_dist):
      self.latched = True
    give = self.state == STOPPED or self.latched
    self.obstacle_m = stop_dist if give else None

    if self.state == STOPPED:
      self.cruise_v_limit = 0.0
    elif self.latched:
      self.cruise_v_limit = (2.0 * 2.4 * 0.9 * max(stop_dist - 1.0, 0.0)) ** 0.5   # A 的 comfort_brake 2.4*0.9
    else:
      self.cruise_v_limit = None

  def _dead_reckon(self, v_ego, dt):
    if self.state == CRUISE:
      self.obstacle_m = None
      return
    self.actual_stop_distance = max(0.0, self.actual_stop_distance - v_ego * dt)
    if self.stop_dist_m is not None:
      self.stop_dist_m = max(0.0, self.stop_dist_m - v_ego * dt)
      if self.obstacle_m is not None:
        self.obstacle_m = self.stop_dist_m

  def _to_cruise(self, reason):
    self._reset_event()
    self.reason = reason

  @property
  def active(self) -> bool:
    return self.state != CRUISE

  @property
  def braking(self) -> bool:
    return self.state == STOPPING and self.obstacle_m is not None
