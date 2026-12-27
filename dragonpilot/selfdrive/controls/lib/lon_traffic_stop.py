"""
dp - Traffic Stop (紅綠燈 / 停止標誌虛擬停止線)，dp1.0_crazy 版

用途：紅綠燈停等的「位置微調」。停不停仍由 e2e 主導，本模組只把 e2e 規劃的停止點變成穩定的虛擬停止線給 MPC。
  planner 最後取 min(MPC, cruise, e2e)，所以本模組只能比 e2e 早停（離線遠一點），不能停得比 e2e 更靠近路口。

來源：
  A = herizon1054/openpilot dplcc  dragonpilot/selfdrive/controls/lib/traffic_stop.py（9e16f60）
  B = ajouatom/openpilot carrot-wip openpilot/selfdrive/carrot/{traffic_stop.py, carrot_functions.py}（67da04a）

主體 = B 的做法（規劃停車就交給 MPC）；沿用 A 的坡頂防護與 M5 航位推算，加上 dp1.0 專屬調整。只輸出一個值給 MPC：
self.obstacle_m（None = 不給），由 long_mpc.py 當第三欄障礙物（不進 radarState）。

與 A / B 的刻意分歧（文件第 12 節）：
  D1 時間基準改用 modelV2.logMonoTime 實際間隔（大模型 eGPU 掉幀時 DT_MDL 不成立）。
  D2 radarState.leadOne.status -> .present（v1.0 cereal 已無 status）。
  D3 進場可行性上限 TOO_LATE_DECEL（3.0）：連停在停止點上都要超過這個減速度（黃燈 / 太晚規劃）就不進入，交給 e2e。
  D4 大模型 <-> 小模型切換（modelV2.big 變化）時清空濾波器，CRUISE 需重新確認；STOPPING / STOPPED 不放手。
     兩個模型走同一套 parser / fill_model_msg，欄位與長度相同（12-24 確認；模擬切換、10 Hz 都停得住，尚無大模型實車 log）。
  D5 modelV2.frameDropPerc 過高時不允許新進場（既有停等照常航位推算）。
  D6 B 的 stop_hold：STOPPING 且車速 < 3 m/s 時，綠燈 / OFF 幀不取消停等（防「離線 2 m 模型突然說走」）。
  D7 不移植 B 的 TrafficStopModelLeadMatcher：v1.0 radard 在 lead_prob > 0.5 就發 vision lead，
     B 需要的「沒有雷達前車但模型看到排隊車」狀況在 dp1.0 幾乎不存在（見文件 3.3）。
  D9 距離平滑改在地面座標、以秒為窗（見 _filter_x）。
  D10 （v4 取消「必須煞車」閘門）改回 B 的做法：規劃停車就由 MPC 接手，用 release_obstacle() 讓遠處煞車平順建立。
  D11 opview 路口先驗（第三階段，A / B 都沒有）：> 50 km/h 進場時，若 opview 在線，要它說前方有路口
      （signal / crossing / rail / junction，或新欄位 jn_m）且距離和模型停止點對得上才進場；opview 不在線 → 只靠模型。
      只擋「新進場」，不取消已經在停的事件。注意：擋下時也不要求純 e2e（wants_e2e = False），
      LBM 開啟且 30 km/h 以上時 e2e 可能被稀釋，會少煞車；LBM 關閉時 e2e 仍完整在 min() 裡。
  ── v5（12-24）：主體 = B。要求：停止線準、由 MPC 停下來，不依賴 e2e / LBM ──
  實車 log（共 7 段）證明遠處的 x[31] 不可信，而且方向不一定：13 段（67 km/h）偏近 15～25 m，29、012 段（約 50 km/h）偏遠 35～45 m；
  約 30 m 內才準。估遠會衝過線，所以原則是「寧近勿遠」。
  D9b 變近立刻跟上、變遠慢慢信（_filter_x）。B 對變近限速（v*dt + 0.5 m/幀）。
  D12 只有模型正在規劃停車的幀才進距離濾波器；其他幀停止線固定在地面、用里程倒數。B 每幀都收，「往前走」幀的 ~140 m 會殘留。
  D13 停等中，規劃仍比現在慢就不算「走」（B：末速 > 5 m/s 就取消，13 段 log 障礙物因此開關 13 次）；
      3 m/s 以上超過 HOLD_MAX_S 沒再規劃停車才放掉。推算用完就是 0，不改用模型距離。
  D14 連續規劃停車 0.25 s 才把障礙物交給 MPC（B 是 1 幀），之後不收回。
  D17 wants_e2e：停車規劃還沒交給 MPC（確認中、太晚 D3）時要求 LBM 改純 e2e。
  D19 前車在停止點後面 10 m 以上時照樣進場（A / B：有前車就不進場）。MPC 本來就取較近的障礙物。
      012 段 log：剩 9 m 時雷達看到路口後面 29～47 m 的車，A / B 都不啟動停止線，MPC 反而想加速。
  D20 B 的「減速 < -1 m/s^2 不判定停車」只用在末速 >= 2 m/s 時；規劃真的會停下就不擋（前車剛消失時才接得住）。
  D21 停住後要連續 0.7 s 規劃「走」才放開。3109 段 log：紅燈停等中模型誤判「走」0.45 s，B / A 會放開起步。
  D22 踩油門後停止線停用 10 s（A / B 相同），但放開油門後 wants_e2e 立刻恢復，讓 LBM 不稀釋 e2e。018 段 log：離停止線約 130 m
      碰一下油門，LBM 開啟時 10 s 內 MPC 沒有停止線、e2e 又被稀釋，等於沒有人煞車。油門踩著時不進場，完全讓給駕駛。
  D23 只有「減速過彎」不算停車（刻意與 A / B 不同）。04 段 log（v5.3 實車）：過路口後的急彎，模型末速 7 m/s（約 0.65 倍車速），
      A / B 的 0.7 會當成停車，煞到 -1.1、放掉後又加速。改成進場要 < 0.6 倍；末速 > 0.6 倍持續 1 s 就放掉。
      這次事件曾規劃到幾乎停下（末速 < 3 m/s）之後，比例放寬回 0.7、猶豫容忍 3 s（D13）照舊。
  D24 前方停著的車（位置穩定 1 s）離模型停止點 10 m 內（D27）= 模型要停在它後面，交給跟車 MPC，並要求純 e2e 避免交接時鬆煞車。
      08 段 log：D19 誤以為車在路口後面，停在前車後約 18 m。
  D27 停著的前車離模型停止點（刻意與 A / B 不同）：
      < 10 m：排隊，交給跟車 MPC（D24）；同一台車不再反覆進出。
      10～20 m：MPC 停止線保留當保護，但不偏近、也補回多停的 2.4 m，停在模型停止點；同時要求純 e2e。
                e2e 煞不夠時由停止線煞住（模擬 e2e 完全不煞：只超過停止點約 0.5 m）。
      > 20 m：可能在路口對面，停止線照 D25 停在停止點前。
      雷達 1 s 內 70% 的幀位置一致就算同一台；v5.4 只要偶爾斷幾幀就重新計時，會多停約 2.4 m。
  D28 交給跟車後雷達斷訊時，用那台車最後確認的地面位置補給 MPC（A / B 都沒有）。100329 段 log 加上斷訊的閉迴路：
      沒有這一項會停在前車後 0 m，有則維持正常跟車距離。前車開走（1 s 內 30% 以上的幀不再是停著）就放掉。
  D25 MPC 對靜止障礙物本來就會留 4～6 m，把這段補回來（近處補 5 m）。004 / 3109 段用影像量到停止線，模型停止點誤差約 1 m，
      v5.3 微調 +1 時卻停在線前 8～9 m。需要重煞的停車（> 2.1 m/s^2）不補，寧近勿遠。A / B 都沒有這一項。
  D29 重煞的停車只在速度還快時不補；車速 8 -> 3 m/s 之間補滿 D25 的距離（A / B 都沒有）。12-27 018 段實車：減速到 -2.7，
      整段只補 0.7 m，車頭停在第一條線（機車停等區後緣）前約 4.5 m，駕駛踩油門補 3.9 m。
      這時速度已低，補回來只會讓最後放鬆煞車，不影響前段煞車力道。用影像量過第一條線的 7 段閉迴路都沒有超過線。
  D18 保留 B 的距離比例但改成 0.85（B 0.7）：v3.1 / v4 整個拿掉過，用 29 段的真實誤差跑閉迴路會超過停止點約 6 m。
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
# 名稱沿用 cp，但模型沒有輸出燈號：RED = 行駛規劃會停下 / 明顯減速（停止點），GREEN = 規劃繼續走，OFF = 不明確
OFF, RED, GREEN = 0, 1, 2

# ── 沿用 A（= cp）的常數 ──────────────────────────────────────────
ENTRY_STEERING_LIMIT_DEG = 50.0
STOPPED_SPEED_MS = 0.3
STOPPED_GRACE_S = 0.5
GREEN_CONFIRM_S = 0.2
STOPPED_GO_CONFIRM_S = 0.7           # D21：已停住時，規劃要連續這麼久都是「走」才放開（B：0.2）
GAS_SUPPRESS_S = 10.0                # 踩油門後停用停止線的時間（A / B 相同）
RECALIBRATE_MIN_DISTANCE_M = 10.0
CANCEL_LEAD_MARGIN_M = 4.0           # A 的值（B 是 2.0）
ENTRY_LEAD_MARGIN_M = 10.0           # D19：前車比停止點遠這麼多 = 在路口後面，停止線照樣啟動
STOPPED_LEAD_V_MS = 1.5              # D24
STOPPED_LEAD_PROB = 0.5              # D24
STOPPED_LEAD_JUMP_M = 3.0            # D24：離中位數超過這個就不算同一台
STOPPED_LEAD_INLIER = 0.7            # D27：1 s 內至少這個比例的幀位置一致
STOPPED_LEAD_CONFIRM_S = 1.0         # D24
STOPPED_LEAD_MARGIN_M = 12.0         # D24 / D27：進場；停著的車比模型停止點遠超過這個才放停止線
STOPPED_LEAD_CANCEL_M = 10.0         # D24 / D27：已進場時放掉停止線，交給跟車
PARKED_GUARD_M = 20.0                # D27：到這個距離為止，停止線保留但不多停（見檔頭）
LEAD_LEAVING_V_MS = 0.4              # D28
PARKED_SHIFT_M = 2.4                 # D27：多停的距離 = 相機到車頭 1.5 m + MPC 剩餘約 0.9 m
PLAN_GO_V_MS = 5.0                   # D23
PLAN_STOP_V_MS = 2.0                 # D20：末速低於這個值 = 真的要停，不是測速照相之類的減速
MEDIAN_WINDOW = 3
MOVING_AVG_S = 0.75                  # = cp 的 15 幀 @ 20 Hz，改成秒（D9）
MODEL_V_WINDOW = 10
STOP_SIGN_MAX_SPEED_KPH = 82.0
STOP_SIGN_DETECT_DIST_BP_KPH = (60.0, 80.0)
STOP_SIGN_DETECT_DIST_M = (120.0, 150.0)
STOP_SIGN_LATERAL_TOLERANCE_M = 5.0
MPC_GAP_M = 5.0                      # D25：補回 MPC 自己留的距離
GAP_NEED_MIN_M = 8.0                 # D25：太近時算出來的減速度不可靠，不列入
MPC_GAP_BP_M = (20.0, 50.0)          # D25：20 m 內補滿，50 m 外不補
MPC_GAP_DECEL_BP = (1.4, 2.1)        # D25：這次停車需要的最大減速度，越急補越少
MPC_GAP_LOW_V_BP = (3.0, 8.0)        # D29：車速降到 3 m/s 時補滿，8 m/s 以上照 D25
CAMERA_TO_FRONT_M = -1.5             # A / B 預設相同（B: TrafficStopDistanceAdjust -150）
OBSTACLE_RELEASE_M = 50.0            # = B get_traffic_stop_obstacle_distance 的 release_distance
CREST_GRADE_THRESHOLD = 0.015        # A 坡頂防護
CREST_HOLD_S = 4.0
CREST_MIN_SPEED_KPH = 30.0
UPHILL_CONFIRM_S = 0.5

# ── dp1.0 新增 ─────────────────────────────────────────────────────
TOO_LATE_DECEL = 3.0                 # D3：連停在停止點上都需要超過這個減速度（m/s^2）-> 不硬停，交給 e2e
STOP_HOLD_SPEED_MS = 3.0             # D6：B 的 stop_hold 速度
STOP_HOLD_TRACK_GAIN = 0.1           # D6：B 的 hold 期間追蹤增益（只追「模型仍在規劃停車」的幀）
MPC_T_FOLLOW = 1.45                  # dp1.0 standard personality 的 T_FOLLOW
MPC_COMFORT_BRAKE = 2.5              # = long_mpc.COMFORT_BRAKE
OPVIEW_GATE_MIN_KPH = 50.0           # D11：這個車速以上才看 opview（12-22 Merlin：40 -> 50）
OPVIEW_FRESH_S = 2.0                 # D11：手機每 0.5 s 送一次，2 s 沒收到 = opview 不在線 -> 只靠模型
OPVIEW_KINDS = ("signal", "crossing", "junction", "rail")  # D11：都算「路口」（rail = 平交道）
OPVIEW_MAX_M = 300.0                 # D11：手機只找前方 300 m
OPVIEW_MATCH_BEFORE_M = 30.0         # D11：路口點可以比模型停止點近這麼多（GPS 誤差、停止點在線後）
OPVIEW_MATCH_AFTER_M = 70.0          # D11：路口點可以比模型停止點遠這麼多（停止線到路口中心、GPS 誤差）
GATE_OFF, GATE_STALE, GATE_MATCH, GATE_BLOCK = 0, 1, 2, 3
DIST_RATIO_BP_KPH = (0.0, 100.0)
DIST_RATIO = (1.0, 0.85)             # B 是 0.7；加上 D9b 後 0.7 會停得太早
CONFIRM_S = 0.25                     # D14：連續規劃停車這麼久才把障礙物交給 MPC，之後不再收回
SLOW_PLAN_RATIO = 0.6                # D23：末速低於目前車速這個比例才當成要停車（A / B：0.7，彎道減速約 0.6～0.7 會誤判）
SLOW_PLAN_RATIO_SURE = 0.7           # D23：確認過真的要停之後放寬回 A / B 的值
GO_RATIO = 0.6                       # D23
GO_HOLD_S = 1.0                      # D23
HOLD_MAX_S = 3.0                     # D13：車速 3 m/s 以上，模型超過這麼久沒再規劃停車 -> 放掉停止線
FRAME_DROP_MAX = 0.2                 # D5：modelV2.frameDropPerc 是百分比，見 update() 換算
MODEL_SWITCH_RECONFIRM_S = 1.0       # D4：模型切換後 CRUISE 進場前需要重新累積的時間


def entry_allowed_by_steer(steering_angle_deg: float) -> bool:
  return abs(steering_angle_deg) < ENTRY_STEERING_LIMIT_DEG


def near_biased(x_end: float, v_ego: float) -> float:
  """= B 的距離比例：車速越快、距離越遠，越把停止點當成比較近。50 m 內逐漸收回到模型原值。"""
  ratio = float(np.interp(v_ego * 3.6, DIST_RATIO_BP_KPH, DIST_RATIO))
  return float(x_end * np.interp(x_end, [0.0, 50.0], [1.0, ratio]))


def mpc_gap(stop_dist: float, need: float, v_ego: float) -> float:
  """D25：MPC 會停在障礙物前 GAP 公尺，把這段補回來。遠處停止點不準，只在近處補滿。"""
  ratio = max(np.interp(need, MPC_GAP_DECEL_BP, [1.0, 0.0]), np.interp(v_ego, MPC_GAP_LOW_V_BP, [1.0, 0.0]))   # D29
  return float(np.interp(stop_dist, MPC_GAP_BP_M, [MPC_GAP_M, 0.0]) * ratio)


def release_obstacle(stop_dist: float, v_ego: float) -> float:
  """= B get_traffic_stop_obstacle_distance：第一次給障礙物時不重踩，越接近 50 m 越完整露出。"""
  safe = v_ego ** 2 / (2.0 * MPC_COMFORT_BRAKE) + MPC_T_FOLLOW * v_ego + MPC_STOP_DISTANCE
  if OBSTACLE_RELEASE_M < stop_dist < safe:
    release = float(np.interp(stop_dist, [OBSTACLE_RELEASE_M, safe], [1.0, 0.0]))
    return safe + release * (stop_dist - safe)
  return stop_dist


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


def opview_gate(v_ego: float, stop_x: float, age_s: float | None, nodes) -> tuple[int, float | None]:
  """D11：回傳 (GATE_*, 對上的路口距離)。GATE_BLOCK 才擋進場。"""
  if v_ego * 3.6 <= OPVIEW_GATE_MIN_KPH:
    return GATE_OFF, None
  if age_s is None or age_s > OPVIEW_FRESH_S:
    return GATE_STALE, None
  best = None
  for kind, d in nodes:
    if kind not in OPVIEW_KINDS or not (-OPVIEW_MATCH_BEFORE_M <= d <= OPVIEW_MAX_M):
      continue
    if stop_x - OPVIEW_MATCH_BEFORE_M <= d <= stop_x + OPVIEW_MATCH_AFTER_M and (best is None or d < best):
      best = d
  return (GATE_MATCH, best) if best is not None else (GATE_BLOCK, None)


class TrafficStop:
  """每個 modelV2 呼叫一次 update()。不讀 Params；開關與距離微調由 planner 傳入。"""

  def __init__(self):
    self.state = CRUISE
    self.obstacle_m: float | None = None      # 給 MPC（閘門後）
    self.stop_dist_m: float | None = None     # 不受閘門影響（log / UI）
    self.cruise_v_limit: float | None = None  # D8：可選巡航上限
    self.wants_e2e = False                    # D17
    self._red_hold = False
    self.traffic_state = OFF
    self.reason = "init"
    self._reset_filters()
    self._reset_event()
    self.gas_suppress_t = 0.0
    self.uphill_hold_t = 0.0
    self.reconfirm_t = 0.0
    self.last_mono = None
    self.last_big = None
    self.handed_over = False                  # D27
    self.hold_lead = False                    # D28
    self.ahead_grade = 0.0
    self.opview_gate = GATE_OFF
    self.opview_node_m: float | None = None

  # ── 內部 ──
  def _reset_filters(self):
    self._median: deque = deque(maxlen=MEDIAN_WINDOW)
    self._avg: deque = deque()
    self.odo = 0.0
    self.parked_guard = False                 # D27
    self.lead_hist = []                       # D24 / D27：停著的前車的地面位置
    self.lead_pos = 0.0
    self._model_v: deque = deque(maxlen=MODEL_V_WINDOW)
    self.x_raw = 0.0
    self.x_rl = 0.0
    self.stop_t = 0.0
    self.start_t = 0.0

  def _reset_event(self):
    self.state = CRUISE
    self.actual_stop_distance = 0.0
    self.grace_t = 0.0
    self.latched = False
    self.go_t = 0.0                           # D21：連續規劃「走」的時間（看當幀末速，不看平均）
    self.sure = False                         # D23：這次事件裡，模型曾經規劃在 10 s 內停下
    self.need_peak = 0.0                      # D25：這次停車最急時需要的減速度
    self.slow_t = 0.0                         # D23
    self.lost_t = 0.0                         # D13：連續沒有規劃停車的時間
    self.obstacle_m = None
    self.stop_dist_m = None
    self.cruise_v_limit = None

  def _filter_x(self, raw_x: float, v_ego: float, dt: float, stop_plan: bool):
    """D9：median(3) -> 平均(0.75 s) 改在「地面座標」做（樣本 = 模型距離 + 本車里程）。
    cp/A 在相對座標以幀數平均，車在移動時平均值落後約 0.35 s * v（50 km/h 約 5 m），
    而且落後量隨模型頻率變（大模型掉幀時更大）。地面座標平均與頻率、車速都無關。
    D12：stop_plan=False 的幀不收樣本。"""
    self.odo += v_ego * dt
    if not stop_plan:
      if self.state == CRUISE:
        self._median.clear()
        self._avg.clear()
      if not self._avg:
        self.x_raw = self.x_rl = float(raw_x)      # 沒有停車樣本：只供 log / 前車判斷
      else:
        self.x_raw = float(np.mean([g for g, _ in self._avg])) - self.odo
        self.x_rl -= v_ego * dt
      return
    self._median.append(raw_x + self.odo)
    self._avg.append((float(np.median(self._median)), dt))
    while len(self._avg) > 1 and sum(d for _, d in list(self._avg)[1:]) > MOVING_AVG_S - 1e-6:
      self._avg.popleft()
    self.x_raw = float(np.mean([g for g, _ in self._avg])) - self.odo
    # D9：變遠照 0.75 s 平均慢慢信；變近只用 3 幀中位數、立刻跟上（B / A 對「變近」限速，29 段 log 因此太晚重踩）
    self.x_rl = min(self.x_raw, float(np.median(self._median)) - self.odo)

  def _classify(self, v_traj, v_ego, a_ego, v_cruise, x_end, y_end, d_rel, dt):
    """A / B 的 check_model_stopping，計數改成秒。"""
    v_kph = v_ego * 3.6
    self._model_v.append(v_traj[-1])
    model_v = sum(self._model_v) / len(self._model_v)
    start_sign = model_v > 5.0 or model_v > (v_traj[0] + 2)
    if self.state == STOPPING and model_v < v_traj[0] * 0.9:   # D13：規劃仍在減速就不算「走」（B 只看末速 > 5 m/s）
      start_sign = False
    if v_kph < 1.0:
      stop_sign = x_end < 20.0 and model_v < 10.0
    elif v_kph < STOP_SIGN_MAX_SPEED_KPH:
      max_dist = np.interp(v_traj[0] * 3.6, STOP_SIGN_DETECT_DIST_BP_KPH, STOP_SIGN_DETECT_DIST_M)
      stop_sign = (x_end < d_rel - 3.0 and x_end < max_dist and
                   (model_v < 3.0 or model_v < v_traj[0] * self._slow_ratio()) and abs(y_end) < STOP_SIGN_LATERAL_TOLERANCE_M)
      # 已確認停車規劃、正由 e2e 減速時（_red_hold）不套用，否則 e2e 一煞過 -1 就取消停車判定（D17）
      if v_cruise != 0 and self.state == CRUISE and a_ego < -1.0 and not self._red_hold and v_traj[-1] >= PLAN_STOP_V_MS:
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
    self._red_hold = self.wants_e2e and self.state == CRUISE
    self.wants_e2e = False

    if not enabled:
      self._reset_event()
      self._reset_filters()   # 停用期間沒有累積里程，舊樣本不能留到重新啟用
      self.reason = "disabled"
      return

    x = model.position.x
    y = model.position.y
    vx = model.velocity.x
    if len(x) < 2 or len(vx) == 0 or len(y) == 0:
      # 模型輸出缺損：不新進場；既有事件以航位推算維持（同 A 的 M5 精神）
      self._dead_reckon(v_ego, dt)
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

    ts = self._classify(vx, v_ego, a_ego, v_cruise, x[-1], y[-1], d_rel, dt)
    stop_plan = ts == RED and vx[-1] < max(3.0, vx[0] * self._slow_ratio())    # D12 / D23
    self.lost_t = 0.0 if stop_plan else self.lost_t + dt
    # D23：10 s 後還有 GO_RATIO 以上的車速 = 過彎減速，不是停車
    self.slow_t = self.slow_t + dt if vx[-1] > max(PLAN_GO_V_MS, vx[0] * GO_RATIO) else 0.0
    self._filter_x(x[-2], v_ego, dt, stop_plan)
    self.traffic_state = ts
    self.sure = self.sure or (self.state == STOPPING and stop_plan and vx[-1] < 3.0)

    # D24：前車停著而且離模型停止點不遠 = 模型是要停在這台車後面，不是停止線
    stopped_lead = self._track_stopped_lead(lead_one, lead_present, dt)
    parked_d = self.lead_pos - self.odo if stopped_lead else d_rel             # D27：用穩定的位置，不用單幀距離
    if stopped_lead:
      lead_clear = parked_d - x[-2] > (PARKED_GUARD_M if self.handed_over else STOPPED_LEAD_MARGIN_M)   # D27
    else:
      lead_clear = not lead_present or d_rel - x[-2] > ENTRY_LEAD_MARGIN_M                              # D19
    self.handed_over = self.handed_over and stopped_lead
    gas = bool(car_state.gasPressed)
    if gas and (self.state == STOPPING or (stop_plan and lead_clear)):       # D22：踩著油門時不進場
      self.gas_suppress_t = GAS_SUPPRESS_S
    else:
      self.gas_suppress_t = max(0.0, self.gas_suppress_t - dt)
    lead_cancels = lead_present and (d_rel - self.x_raw) < CANCEL_LEAD_MARGIN_M
    lead_takes_over = stopped_lead and (parked_d - self.x_raw) < STOPPED_LEAD_CANCEL_M
    # D27：10～20 m：MPC 停止線保留當保護，但停在模型停止點，不比 e2e 早停
    self.parked_guard = stopped_lead and STOPPED_LEAD_CANCEL_M <= parked_d - self.x_raw < PARKED_GUARD_M
    stop_hold = self.state == STOPPING and v_ego < STOP_HOLD_SPEED_MS   # D6

    frame_drop = float(getattr(model, "frameDropPerc", 0.0)) / 100.0

    if self.state == CRUISE:
      uphill = self.uphill_hold_t > 0.0
      crest_ok = (not uphill) or (v_ego * 3.6 <= CREST_MIN_SPEED_KPH and self.stop_t >= UPHILL_CONFIRM_S)
      if (lead_clear and stop_plan and entry_allowed_by_steer(car_state.steeringAngleDeg) and
          self.gas_suppress_t == 0.0 and crest_ok and self.reconfirm_t == 0.0 and frame_drop <= FRAME_DROP_MAX):
        if opview is not None:
          self.opview_gate, self.opview_node_m = opview_gate(v_ego, self.x_rl, *opview)
        else:
          self.opview_gate, self.opview_node_m = GATE_OFF, None
        if self.opview_gate == GATE_BLOCK:                         # D11
          self.reason = "opview_no_junction"
        elif v_ego ** 2 / (2.0 * max(self.x_rl, 0.5)) <= TOO_LATE_DECEL:   # D3
          self.state = STOPPING
          self.actual_stop_distance = self._line_target(v_ego)
          self.reason = "enter"
        else:
          self.reason = "entry_too_late"
    elif self.state == STOPPING:
      if gas:
        self._to_cruise("gas")
      elif lead_cancels or lead_takes_over:
        self.handed_over = lead_takes_over                       # D27：同一台停著的車不再反覆進出
        self._to_cruise("lead")
      elif ts == GREEN and not stop_hold:
        self._to_cruise("green")
      elif (self.lost_t > HOLD_MAX_S or (self.slow_t >= GO_HOLD_S - 1e-6 and not self.sure)) and not stop_hold:
        self._to_cruise("plan_lost")
      else:
        if stop_hold:
          # B：只追「模型仍在規劃停車」的幀，綠燈/OFF 幀照航位推算
          if self.actual_stop_distance > RECALIBRATE_MIN_DISTANCE_M and stop_plan:
            self.actual_stop_distance += STOP_HOLD_TRACK_GAIN * (self.x_rl - self.actual_stop_distance)
        elif stop_plan and self.x_rl > RECALIBRATE_MIN_DISTANCE_M:
          self.actual_stop_distance = self._line_target(v_ego)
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
        self.go_t = self.go_t + dt if vx[-1] > 5.0 else 0.0
        if self.grace_t == 0.0 and ts == GREEN and self.go_t >= STOPPED_GO_CONFIRM_S - 1e-6 and not car_state.leftBlinker:
          self._to_cruise("green")
        self.grace_t = max(0.0, self.grace_t - dt)

    # D17：opview 擋下（前方沒路口）時不要求，避免把誤判的停車交給 e2e 放大
    stop_plan_confirmed = (self.stop_t >= CONFIRM_S - 1e-6 and (lead_clear or stopped_lead) and not gas and
                           not (self.state == CRUISE and opview is not None and
                                opview_gate(v_ego, self.x_rl, *opview)[0] == GATE_BLOCK) and
                           entry_allowed_by_steer(car_state.steeringAngleDeg))
    self.wants_e2e = stop_plan_confirmed or self.state == STOPPING
    if self.state == CRUISE:
      # D28：交給跟車後雷達可能斷訊，用停著的前車最後確認的位置補給 MPC（雷達看得到時兩者相同，不改變跟車）
      self.hold_lead = stopped_lead and not gas and (self.hold_lead or self.handed_over or self.stop_t >= CONFIRM_S - 1e-6)
      lead_leaving = lead_present and lead_one.vLead > LEAD_LEAVING_V_MS and v_ego < STOPPED_SPEED_MS     # 自己停著、前車開始動：馬上放開
      self.obstacle_m = max(0.0, parked_d) if self.hold_lead and not lead_leaving else None
      self.stop_dist_m = None
      self.cruise_v_limit = None
      return

    # 停止線固定在地面：每幀以車速航位推算（A / B 相同）
    self.actual_stop_distance = max(0.0, self.actual_stop_distance - v_ego * dt)
    # D13：用完就是 0，不再改用模型距離
    stop_dist = max(0.0, self.actual_stop_distance + CAMERA_TO_FRONT_M - distance_adjust_m)
    self.stop_dist_m = stop_dist
    if stop_dist > GAP_NEED_MIN_M:                                           # D25
      self.need_peak = max(self.need_peak, v_ego ** 2 / (2.0 * stop_dist))

    if self.stop_t >= CONFIRM_S - 1e-6:                                      # D14
      self.latched = True
    give = self.state == STOPPED or self.latched
    self.wants_e2e = self.wants_e2e and (not give or self.parked_guard)     # D27：停止線與純 e2e 同時作用
    gap = MPC_GAP_M + PARKED_SHIFT_M if self.parked_guard else mpc_gap(stop_dist, self.need_peak, v_ego)
    self.obstacle_m = release_obstacle(stop_dist + gap, v_ego) if give else None
    if self.parked_guard and give:
      self.obstacle_m = min(self.obstacle_m, max(0.0, parked_d))            # D28

    if self.state == STOPPED:
      self.cruise_v_limit = 0.0
    elif self.latched:
      self.cruise_v_limit = (2.0 * 2.4 * 0.9 * max(stop_dist - 1.0, 0.0)) ** 0.5   # A 的 comfort_brake 2.4*0.9
    else:
      self.cruise_v_limit = None

  def _line_target(self, v_ego: float) -> float:
    return self.x_rl if self.parked_guard else near_biased(self.x_rl, v_ego)      # D27：保護用的線不偏近

  def _slow_ratio(self) -> float:
    return SLOW_PLAN_RATIO_SURE if self.sure else SLOW_PLAN_RATIO

  def _track_stopped_lead(self, lead, present, dt):
    """D24 / D27：最近 STOPPED_LEAD_CONFIRM_S 內，至少 STOPPED_LEAD_INLIER 的幀都看到同一個地面位置的停著的車。

    用比例而不是連續計時，雷達偶爾跳一下或斷幾幀不會重來；一直亂跳（012 段：26～50 m）仍然不算。
    """
    ok = present and abs(lead.vLead) <= STOPPED_LEAD_V_MS and lead.modelProb >= STOPPED_LEAD_PROB
    self.lead_hist.append(self.odo + lead.dRel if ok else None)
    n = max(1, int(round(STOPPED_LEAD_CONFIRM_S / dt)))
    self.lead_hist = self.lead_hist[-n:]
    seen = [p for p in self.lead_hist if p is not None]
    if len(seen) < STOPPED_LEAD_INLIER * n:
      return False
    self.lead_pos = float(np.median(seen))
    return sum(abs(p - self.lead_pos) < STOPPED_LEAD_JUMP_M for p in seen) >= STOPPED_LEAD_INLIER * n

  def _dead_reckon(self, v_ego, dt):
    self.odo += v_ego * dt    # 濾波器樣本在地面座標，里程不能漏
    if self.state == CRUISE:
      return
    self.actual_stop_distance = max(0.0, self.actual_stop_distance - v_ego * dt)
    if self.stop_dist_m is not None:
      self.stop_dist_m = max(0.0, self.stop_dist_m - v_ego * dt)
      if self.obstacle_m is not None:
        self.obstacle_m = release_obstacle(self.stop_dist_m + mpc_gap(self.stop_dist_m, self.need_peak, v_ego), v_ego)

  def _to_cruise(self, reason):
    self._reset_event()
    self.reason = reason

  @property
  def active(self) -> bool:
    return self.state != CRUISE

  @property
  def braking(self) -> bool:
    return self.state == STOPPING and self.obstacle_m is not None
