"""
dp - Traffic Stop (紅綠燈 / 停止標誌虛擬停止線)，dp1.0_crazy 版

用途：紅綠燈停等的「位置微調」。停不停仍由 e2e 主導，本模組只把 e2e 規劃的停止點變成穩定的虛擬停止線給 MPC。
  planner 最後取 min(MPC, cruise, e2e)，所以本模組只能比 e2e 早停（離線遠一點），不能停得比 e2e 更靠近路口。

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
  D12 只有「模型正在規劃停車」（ts == RED 且當幀末速 < STOP_PLAN_V_MAX，見 D16）的幀才進距離濾波器；CRUISE 遇到非 RED 就清空，STOPPING / STOPPED 則保留樣本
      並用里程往前推。A / B 每一幀都收，綠燈幀的 ~140 m 會殘留：第一次判定停車時距離錯（D3 失效、太晚鎖存），
      低速誤判「可走」時停止線會往前跳。B 的 stop_hold 用未濾波的 x[31] 只避開後者；這裡從源頭擋掉。
  D13 停止線推算用完就是 0，不改用模型距離（= B 在 e2eStop 的行為；A 會改用模型距離，低速時會往前跳）。
  D14 鎖存前要連續規劃停車 0.25 s（濾波器變準後，單幀誤判會立刻踩煞車，所以要確認），鎖存當下再檢查一次 D3。
  D15 模型太晚規劃停車時的連續過渡：照原位置停需要 > ENTRY_MAX_DECEL 時，停止線在鎖存當下一次往前移到剛好可行（soft_shift_m），
      但車頭至少離虛擬停止點 LATE_MARGIN_M；仍不可行才不進場，交給 e2e。避免同一路口有時停 8 m、有時退回 e2e。
  D16 模型在 10 s 內真的規劃到停下（末速 < STOP_PLAN_V_MAX）才進場。遠處剛出現停車規劃時末速還有 3～6 m/s，x[31] 只是「10 s 後的
      位置」，不是停止線：實車 log（12-22，67 km/h）停止線 150 m、x[31] 127 m，MPC 踩到 -2.1（e2e 只要 -0.9）又放開；
      末速 < 2 m/s 後兩者只差幾公尺。進場前由 e2e 先減速（wants_e2e）。
  D17 wants_e2e：模型已規劃停車但障礙物還沒交給 MPC（含太晚、交給 e2e）時為 True，planner 用它要求 LBM 改純 e2e。
      LBM 在 30 km/h 以上可能把 e2e 稀釋到幾乎為 0，沒有這個旗標時「交給 e2e」等於沒有人煞車。
  D18 不用 cp 的高速縮短比例（100 km/h 0.7）。那是補償遠處距離不準；D16 之後距離已準，縮短只會先踩重再放開。
      真 acados 閉迴路：停車位置由 0～13 m 收斂到 6～8 m，減速度也較小。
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
DIST_RATIO_SPEED_BP_KPH = (0.0, 100.0)
DIST_RATIO = (1.0, 1.0)              # D18：cp / A 是 (1.0, 0.7)
DIST_FADE_BP_M = (0.0, 50.0)
STOPPED_SPEED_MS = 0.3
STOPPED_GRACE_S = 0.5
GREEN_CONFIRM_S = 0.2
GAS_SUPPRESS_S = 10.0
RECALIBRATE_MIN_DISTANCE_M = 10.0
CANCEL_LEAD_MARGIN_M = 4.0           # A 的值（B 是 2.0）
MEDIAN_WINDOW = 3
MOVING_AVG_S = 0.75                  # = cp 的 15 幀 @ 20 Hz，改成秒（D9）
MODEL_V_WINDOW = 10
RATE_LIMIT_CLOSING_MARGIN_M = 0.5
STOP_SIGN_MAX_SPEED_KPH = 82.0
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
ENTRY_MAX_DECEL = 2.0                # D3：進場時估算需要的減速度上限（m/s^2）；3.0 時真 acados 峰值會到 -3.4，2.0 約 -2.3
STOP_HOLD_SPEED_MS = 3.0             # D6：B 的 stop_hold 速度
STOP_HOLD_TRACK_GAIN = 0.1           # D6：B 的 hold 期間追蹤增益（只追「模型仍在規劃停車」的幀）
GATE_MPC_GEOMETRY = True            # D10：閘門扣掉 MPC 的 6 m 與 t_follow*v
GATE_T_FOLLOW = 1.45                 # dp1.0 standard personality 的 T_FOLLOW
OPVIEW_GATE_MIN_KPH = 50.0           # D11：這個車速以上才看 opview（12-22 Merlin：40 -> 50）
OPVIEW_FRESH_S = 2.0                 # D11：手機每 0.5 s 送一次，2 s 沒收到 = opview 不在線 -> 只靠模型
OPVIEW_KINDS = ("signal", "crossing", "junction", "rail")  # D11：都算「路口」（rail = 平交道）
OPVIEW_MAX_M = 300.0                 # D11：手機只找前方 300 m
OPVIEW_MATCH_BEFORE_M = 30.0         # D11：路口點可以比模型停止點近這麼多（GPS 誤差、停止點在線後）
OPVIEW_MATCH_AFTER_M = 70.0          # D11：路口點可以比模型停止點遠這麼多（停止線到路口中心、GPS 誤差）
GATE_OFF, GATE_STALE, GATE_MATCH, GATE_BLOCK = 0, 1, 2, 3
STOP_PLAN_V_MAX = 2.0                # D16：模型 10 s 末速低於這個值（m/s），x[31] 才當作停止點
LATE_MARGIN_M = 1.5                  # D15：模型太晚規劃停車時，車頭至少離虛擬停止點這麼遠
LATCH_CONFIRM_S = 0.25               # D14：連續規劃停車這麼久才把障礙物交給 MPC（wants_e2e 也用）
FRAME_DROP_MAX = 0.2                 # D5：modelV2.frameDropPerc 是百分比，見 update() 換算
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


def nearest_obstacle(stop_point_m: float) -> float:
  """D15：允許的最近障礙物位置（MPC 會停在它前面 MPC_STOP_DISTANCE）。"""
  return stop_point_m + MPC_STOP_DISTANCE - LATE_MARGIN_M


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
    self.ahead_grade = 0.0
    self.opview_gate = GATE_OFF
    self.opview_node_m: float | None = None

  # ── 內部 ──
  def _reset_filters(self):
    self._median: deque = deque(maxlen=MEDIAN_WINDOW)
    self._avg: deque = deque()
    self.odo = 0.0
    self._model_v: deque = deque(maxlen=MODEL_V_WINDOW)
    self.x_raw = 0.0
    self.x_rl = 0.0
    self.stop_t = 0.0
    self.plan_t = 0.0                         # D14 / D16：連續「真的規劃到停下」的時間
    self.start_t = 0.0

  def _reset_event(self):
    self.state = CRUISE
    self.actual_stop_distance = 0.0
    self.ref_speed_kph = 0.0
    self.grace_t = 0.0
    self.latched = False
    self.soft_shift_m = 0.0                   # D15：本次停等往前移的距離（鎖存時決定，之後固定）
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
    fresh = not self._avg
    self._median.append(raw_x + self.odo)
    self._avg.append((float(np.median(self._median)), dt))
    while len(self._avg) > 1 and sum(d for _, d in list(self._avg)[1:]) > MOVING_AVG_S - 1e-6:
      self._avg.popleft()
    self.x_raw = float(np.mean([g for g, _ in self._avg])) - self.odo
    max_step = v_ego * dt + RATE_LIMIT_CLOSING_MARGIN_M
    if fresh:
      self.x_rl = self.x_raw                       # 第一個停車樣本：不受先前綠燈距離的限速拖累
      return
    self.x_rl = max(self.x_raw, self.x_rl - max_step) if self.x_raw < self.x_rl else self.x_raw

  def _classify(self, v_traj, v_ego, a_ego, v_cruise, x_end, y_end, d_rel, dt):
    """A / B 的 check_model_stopping，計數改成秒。"""
    v_kph = v_ego * 3.6
    self._model_v.append(v_traj[-1])
    model_v = sum(self._model_v) / len(self._model_v)
    start_sign = model_v > 5.0 or model_v > (v_traj[0] + 2)
    if v_kph < 1.0:
      stop_sign = x_end < 20.0 and model_v < 10.0
    elif v_kph < STOP_SIGN_MAX_SPEED_KPH:
      max_dist = np.interp(v_traj[0] * 3.6, STOP_SIGN_DETECT_DIST_BP_KPH, STOP_SIGN_DETECT_DIST_M)
      stop_sign = (x_end < d_rel - 3.0 and x_end < max_dist and
                   (model_v < 3.0 or model_v < v_traj[0] * 0.7) and abs(y_end) < STOP_SIGN_LATERAL_TOLERANCE_M)
      # 已確認停車規劃、正由 e2e 減速時（_red_hold）不套用，否則 e2e 一煞過 -1 就取消停車判定（D17）
      if v_cruise != 0 and self.state == CRUISE and a_ego < -1.0 and not self._red_hold:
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
    stop_plan = ts == RED and vx[-1] < STOP_PLAN_V_MAX                       # D16
    self.plan_t = self.plan_t + dt if stop_plan else 0.0
    self._filter_x(x[-2], v_ego, dt, stop_plan)
    self.traffic_state = ts

    gas = bool(car_state.gasPressed)
    if gas and self.state == STOPPING:
      self.gas_suppress_t = GAS_SUPPRESS_S
    else:
      self.gas_suppress_t = max(0.0, self.gas_suppress_t - dt)

    lead_cancels = lead_present and (d_rel - self.x_raw) < CANCEL_LEAD_MARGIN_M
    stop_hold = self.state == STOPPING and v_ego < STOP_HOLD_SPEED_MS   # D6

    frame_drop = float(getattr(model, "frameDropPerc", 0.0)) / 100.0

    if self.state == CRUISE:
      uphill = self.uphill_hold_t > 0.0
      crest_ok = (not uphill) or (v_ego * 3.6 <= CREST_MIN_SPEED_KPH and self.stop_t >= UPHILL_CONFIRM_S)
      if (not lead_present and stop_plan and entry_allowed_by_steer(car_state.steeringAngleDeg) and
          self.gas_suppress_t == 0.0 and crest_ok and self.reconfirm_t == 0.0 and frame_drop <= FRAME_DROP_MAX):
        ref = max(0.0, v_ego * 3.6)
        cand = virtual_stop_distance(self.x_rl, ref)
        obstacle = max(0.0, cand + CAMERA_TO_FRONT_M - distance_adjust_m)
        if opview is not None:
          self.opview_gate, self.opview_node_m = opview_gate(v_ego, self.x_rl, *opview)
        else:
          self.opview_gate, self.opview_node_m = GATE_OFF, None
        if self.opview_gate == GATE_BLOCK:                         # D11
          self.reason = "opview_no_junction"
        elif required_decel(v_ego, max(obstacle, nearest_obstacle(cand))) <= ENTRY_MAX_DECEL:   # D3 / D15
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
        cand = virtual_stop_distance(self.x_rl, self.ref_speed_kph)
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

    # D17：opview 擋下（前方沒路口）時不要求，避免把誤判的停車交給 e2e 放大
    stop_plan_confirmed = (self.stop_t >= LATCH_CONFIRM_S - 1e-6 and not lead_present and self.gas_suppress_t == 0.0 and
                           not (self.state == CRUISE and opview is not None and
                                opview_gate(v_ego, self.x_rl, *opview)[0] == GATE_BLOCK) and
                           entry_allowed_by_steer(car_state.steeringAngleDeg))
    self.wants_e2e = stop_plan_confirmed or self.state == STOPPING
    if self.state == CRUISE:
      self.obstacle_m = None
      self.stop_dist_m = None
      self.cruise_v_limit = None
      return

    # 停止線固定在地面：每幀以車速航位推算（A / B 相同）
    self.actual_stop_distance = max(0.0, self.actual_stop_distance - v_ego * dt)
    # D13：用完就是 0，不再改用模型距離
    stop_dist = max(0.0, self.actual_stop_distance + CAMERA_TO_FRONT_M - distance_adjust_m)
    self.stop_dist_m = stop_dist

    if (self.state == STOPPING and not self.latched and must_brake(v_ego, stop_dist) and
        self.plan_t >= LATCH_CONFIRM_S - 1e-6):
      need = v_ego ** 2 / (2.0 * ENTRY_MAX_DECEL) + MPC_STOP_DISTANCE      # 剛好以上限減速停住的障礙物位置
      if need > max(stop_dist, nearest_obstacle(self.actual_stop_distance)):   # D14：確認期間停止點縮得太近 -> 交給 e2e
        self._to_cruise("entry_too_late")
        return
      self.soft_shift_m = max(0.0, need - stop_dist)                       # D15
      self.latched = True
    if self.soft_shift_m > 0.0:
      stop_dist = max(stop_dist, min(stop_dist + self.soft_shift_m, nearest_obstacle(self.actual_stop_distance)))
      self.stop_dist_m = stop_dist
    give = self.state == STOPPED or self.latched
    self.wants_e2e = self.wants_e2e and not give
    self.obstacle_m = stop_dist if give else None

    if self.state == STOPPED:
      self.cruise_v_limit = 0.0
    elif self.latched:
      self.cruise_v_limit = (2.0 * 2.4 * 0.9 * max(stop_dist - 1.0, 0.0)) ** 0.5   # A 的 comfort_brake 2.4*0.9
    else:
      self.cruise_v_limit = None

  def _dead_reckon(self, v_ego, dt):
    self.odo += v_ego * dt    # 濾波器樣本在地面座標，里程不能漏
    if self.state == CRUISE:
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
