"""
dp - 動態 E2E（OSM），comma 端版本。

用 osm_mapd 的 liveMapDataSP.e2eAhead（前方號誌 / 平交道）決定什麼時候要求純 e2e，取代手機 opview 送的指令：
沒有 WiFi / HTTP 來回，iPhone 使用者也能用。輸出只有 self.active，由 planner 交給 LBM。

判斷規則移植自 opview-tw newmain lib/services/osm/ 的 osm_roads.dart ExpDecider、osm_cameras.dart CameraDecider、
osm_curve.dart CurveDecider（b42f359）。與 opview 的刻意分歧：
  1. 沒有延遲補償。opview 的提前距離另外加了「車速 × 1.35 s（測速 2.0 s）」補手機確認、判斷、送指令和 comma 反應的時間；
     這裡在 comma 上判斷，全部拿掉（2026-12-29 使用者指定）。進入也不再確認：
     號誌 / 平交道 / 路口、測速、彎道進入距離內當幀就切（2026-12-30 使用者指定）。交回的確認都還是 0.5 s，避免來回跳。
     號誌 / 平交道 / 路口距離公式裡的「車速 × 1 s」反應時間也拿掉（同日使用者指定）；測速、彎道的 1 s 照 opview 保留。
  2. 沒有相機確認：上下重疊分不出哪一層、或有相鄰平行道路時，車速 >= 70 km/h 一律不切；70 以下照最近的號誌切。
  3. 沒標號誌的路口預設不切（opview 預設是開相機確認）；junctions=True = opview 的「全部路口」：上下重疊時不算、上限 80 km/h。
  4. 測速照相：所有道路都算；上下重疊分不出哪一層時不採用新的測速點。「僅警告」至少提前 5 秒警示。
  5. 彎道：門檻（0.35 g）與距離比例（0.6 / 1.0 / 1.5）相同；急彎點由 osm_mapd e2e_curve.go 找，每 5 m 一點。
     短暫比對不到道路時照車速推算（opview 是立刻交回）。
  6. 「號誌畫在路口中心」無法判斷（osm_mapd 沒輸出路口中心），最小距離一律多算停止線 10 m，也就是偏早切。
"""
import math

ENTER_KPH = (40.0, 90.0)
PROFILES = ("short", "mid", "long")
ENTER_DIST_M = {"short": (40.0, 160.0), "mid": (50.0, 170.0)}
MIN_DECEL = {"short": 1.5, "mid": 1.2}
MIN_CAP_M = {"short": 100.0, "mid": 110.0}
STOP_LINE_M = 10.0
LONG_DECEL = 1.0
MAX_AHEAD_M = 300.0

PASS_M = 10.0              # 通過號誌這麼遠才交回
MAX_KPH = 80.0             # 這個車速以上不要求
MAX_KPH_HIGH = 90.0        # 省道等級（trunk / primary）
HIGH_CLASSES = ("trunk", "primary", "trunk_link", "primary_link")
STACKED_KPH = 70.0
CAP_HYST_KPH = 3.0         # 切了之後要超過車速上限（80 / 90 / 重疊 70）這麼多才交回，在上限附近不會來回切
CONFIRM_S = 0.5            # 交回要連續這麼久；進入不確認，當幀就切

HOLD_WITHIN_M = 25.0       # 換目標時，舊目標在這之內就保留到通過
CAM_MODES = (None, 5, 10, 15)   # 設定 dp_lon_osm_e2e_cam：關閉（僅警告）/ +5 / +10 / +15 km/h
CAM_ALERT_S = 4.0
CAM_ALERT_LEAD_S = 5.0     # 僅警告：至少提前這麼久
CURVE_MODES = (None, "short", "mid", "long")   # 設定 dp_lon_osm_e2e_curve
CAM_MAX_SECTION_M = 20000.0
CAM_LEFT_ROAD_S = 3.0      # 區間測速：比對到別條路這麼久 = 已離開區間道路
TARGET_KEEP_S = 8.0        # 比對不到道路 / 沒有新訊息時，用車速推算多久
FUSED_STD_MAX_M = 15.0     # 慣導融合解的水平標準差上限
RAW_STD_MAX_M = 25.0       # 還沒融合、直接用 GPS 時的上限
NO_TARGET_M = -1000.0


def enter_distance(v_ego: float, profile: str = "mid") -> float:
  """要求 e2e 的距離（m），v_ego 為 m/s。"""
  v = max(v_ego, 0.0)
  p = profile if profile in ENTER_DIST_M else "mid"
  lo, hi = ENTER_DIST_M[p]
  k = min(max((v * 3.6 - ENTER_KPH[0]) / (ENTER_KPH[1] - ENTER_KPH[0]), 0.0), 1.0)
  min_m = min(v * v / (2 * MIN_DECEL[p]) + STOP_LINE_M, MIN_CAP_M[p])
  d = max(lo + (hi - lo) * k, min_m)
  if profile == "long":
    d = min(max(v * v / (2 * LONG_DECEL), d), MAX_AHEAD_M)
  return d


class ExpDecider:
  """進入 / 維持 / 解除（opview ExpDecider.update）。進入當幀就切，解除要連續 CONFIRM_S。"""
  def __init__(self):
    self.reset()

  def reset(self):
    self.active = False
    self.active_id = None
    self.speed_ok = True
    self._pending = False
    self._pending_t = 0.0
    self._sp_pending = True
    self._sp_t = 0.0

  def update(self, dt, d, v, target_id, stacked, limit_kph, enter_m):
    same = self.active and target_id == self.active_id
    # 維持中的同一個目標到通過 PASS_M；新目標要還沒過、而且在進入距離內
    cand = d is not None and (d >= -PASS_M if same else 0.0 < d <= enter_m)
    if stacked:
      cand = cand and v * 3.6 < STACKED_KPH + (CAP_HYST_KPH if self.active else 0.0)
    if cand == self._pending:
      self._pending_t += dt
    else:
      self._pending, self._pending_t = cand, 0.0
    if self._pending != self.active and self._pending_t >= (0.0 if self._pending else CONFIRM_S) - 1e-6:
      self.active = self._pending
    if not self.active:
      self.active_id = None
    elif self.active_id is None or (cand and target_id != self.active_id):
      self.active_id = target_id

    ok = v * 3.6 < limit_kph + (CAP_HYST_KPH if self.command else 0.0)
    if ok == self._sp_pending:
      self._sp_t += dt
    else:
      self._sp_pending, self._sp_t = ok, 0.0
    if self._sp_pending != self.speed_ok and self._sp_t >= (0.0 if self._sp_pending and cand else CONFIRM_S) - 1e-6:
      self.speed_ok = self._sp_pending

  @property
  def command(self) -> bool:
    return self.active and self.speed_ok


class CameraDecider:
  """測速照相（opview CameraDecider.update）。tol_kph = None：關閉，只警告。
  切了之後到通過測速點才交回；區間測速：區間內降到觸發速度 − 3 km/h 以下交回，再超速再切。"""
  DECEL = 0.8
  BUFFER_S = 1.0
  CAP_FAST_M = 600.0
  CAP_M = 300.0
  EXIT_S = 3.0
  SECTION_HYST_KPH = 3.0

  def __init__(self):
    self.reset()

  def reset(self):
    self.active = False
    self.active_id = None
    self.alert_only = True
    self.why = "none"
    self._pending = False
    self._pending_t = 0.0

  @classmethod
  def enter_m(cls, v: float, limit_kph: float, fast: bool) -> float:
    vl = min(limit_kph / 3.6, v)
    d = (v * v - vl * vl) / (2 * cls.DECEL) + vl * cls.BUFFER_S
    return min(d, cls.CAP_FAST_M if fast else cls.CAP_M)

  @classmethod
  def exit_m(cls, v: float) -> float:
    return max(PASS_M, v * cls.EXIT_S)

  def update(self, dt, d, v, cam_id, limit_kph, section_m, fast, tol_kph):
    self.alert_only = tol_kph is None
    kph = v * 3.6
    trig = 0.0 if self.alert_only else limit_kph + tol_kph   # 只警告：不管車速
    out = self.exit_m(v)
    same = self.active and cam_id == self.active_id
    if d is None or limit_kph <= 0:
      cand, self.why = False, "none"
    elif section_m > 0 and d < 0:
      cand = d >= -section_m - (out if same else 0.0) and kph > trig - (self.SECTION_HYST_KPH if same else 0.0)
      self.why = "section" if cand else "under"
    elif same:
      cand = d >= -out
      self.why = "hold" if cand else "passed"
    elif kph <= trig:
      cand, self.why = False, "under"
    elif d > (max(self.enter_m(v, limit_kph, fast), v * CAM_ALERT_LEAD_S) if self.alert_only else self.enter_m(v, trig, fast)):
      cand, self.why = False, "far"
    else:
      cand, self.why = d >= -PASS_M, "over"
    if cand == self._pending:
      self._pending_t += dt
    else:
      self._pending, self._pending_t = cand, 0.0
    if self._pending != self.active and self._pending_t >= (0.0 if self._pending else CONFIRM_S) - 1e-6:
      self.active = self._pending
    if not self.active:
      self.active_id = None
    elif self.active_id is None or (cand and cam_id != self.active_id):
      self.active_id = cam_id

  @property
  def command(self) -> bool:
    return self.active and not self.alert_only


class CurveDecider:
  """急彎前切（opview CurveDecider.update）：照目前車速過彎的預估側向加速度 v² × |k| 超過 0.35 g，而且在進入距離內；
  維持到通過符合條件的最遠那點 PASS_M，中途減速也不解除。"""
  LAT_G = 0.35
  GRAVITY = 9.80665
  LAT_ACCEL_MAX = LAT_G * GRAVITY   # 3.43 m/s²，只決定切不切
  LAT_ACCEL_TARGET = 2.0            # 建議過彎車速用，只決定多早切
  REACT_S = 1.0
  DECEL = 0.8
  DIST = {"short": (0.6, 240.0), "mid": (1.0, 400.0), "long": (1.5, 600.0)}   # 預留距離的比例、上限

  def __init__(self):
    self.reset()

  def reset(self):
    self.active = False
    self.why = "off"
    self.crit: tuple[float, float] | None = None   # 最急迫的急彎點 (里程, 曲率)
    self._hold_odo: float | None = None
    self._pending = False
    self._pending_t = 0.0

  @classmethod
  def enter_m(cls, v: float, k: float, profile: str) -> float:
    ratio, cap = cls.DIST[profile]
    vt2 = cls.LAT_ACCEL_TARGET / abs(k)   # 建議過彎車速的平方
    return min(ratio * (v * cls.REACT_S + max(v * v - vt2, 0.0) / (2 * cls.DECEL)), cap)

  def update(self, dt, odo, v, points, profile):
    """points：[(里程, 有號曲率)]；profile：None = 關閉"""
    cand, self.crit = False, None
    if profile is None:
      self.why = "off"
    else:
      best, far, fast = -math.inf, None, False
      for p_odo, k in points:
        r = p_odo - odo
        if r < -PASS_M or v * v * abs(k) <= self.LAT_ACCEL_MAX:
          continue
        fast = True
        need = self.enter_m(v, k, profile) - r
        if need >= 0:
          cand = True
          far = p_odo if far is None else max(far, p_odo)
        if need > best:
          best, self.crit = need, (p_odo, k)
      if cand:
        self.why = "over"
        self._hold_odo = far if self._hold_odo is None else max(self._hold_odo, far)
      elif self.active and self._hold_odo is not None and odo <= self._hold_odo + PASS_M:
        cand, self.why = True, "hold"
      else:
        self.why = "far" if fast else ("under" if points else "none")
    if cand == self._pending:
      self._pending_t += dt
    else:
      self._pending, self._pending_t = cand, 0.0
    if self._pending != self.active and self._pending_t >= (0.0 if self._pending else CONFIRM_S) - 1e-6:
      self.active = self._pending
    if not self.active and not cand:
      self._hold_odo = None


class OsmE2E:
  """每個 modelV2 呼叫一次。目標距離存成「里程」，兩筆地圖訊息之間、短暫沒訊號時照車速推算。"""
  def __init__(self):
    self.decider = ExpDecider()
    self.cam_decider = CameraDecider()
    self.curve_decider = CurveDecider()
    self.junctions = False
    self.reset()

  def reset(self):
    self.decider.reset()
    self.cam_decider.reset()
    self.curve_decider.reset()
    self.curves: list[tuple[float, float]] = []       # 急彎點 (里程, 曲率)
    self.cam = None            # (id, 所在里程, 速限, 區間長度, 國道 / 快速道路, 道路名稱)
    self.cam_alert = False
    self.cam_over = False
    self._cam_alert_t = 0.0
    self._cam_alerted_id = None
    self._cam_left_t = 0.0
    self._road = ("", "")
    self._ambiguous = False
    self._all: list[tuple[int, float, str]] = []      # 含沒標號誌的路口（junction_prior 用）
    self._now = 0.0
    self.odo = 0.0
    self.targets: list[tuple[int, float, str]] = []   # (id, 目標所在里程, kind)，近到遠
    self.cur: tuple[int, float, str] | None = None
    self.stacked = False
    self.highway = ""
    self.enter_m = 0.0
    self.reason = "off"
    self._last_t: float | None = None
    self._last_msg_mono = 0
    self._good_t: float | None = None
    self._bad_why = "no_map"

  @property
  def active(self) -> bool:
    return self.decider.command or self.cam_decider.command or self.curve_decider.active

  @property
  def cam_m(self) -> float:
    return NO_TARGET_M if self.cam is None else self.cam[1] - self.odo

  @property
  def curve_m(self) -> float:
    """到最急迫的急彎點；減速後沒有符合的點、但還在維持時 = 維持到哪裡（opview _publish 的 curveM，只給顯示用）"""
    c = self.curve_decider
    if c.crit is not None:
      return c.crit[0] - self.odo
    return c._hold_odo - self.odo if c.active and c._hold_odo is not None else NO_TARGET_M

  def junction_prior(self):
    """給 traffic stop 的路口先驗（D11）：(資料年齡 s, [(種類, 距離 m)])，和開關「沒標號誌的路口也切」無關。
    沒開功能 = None；不確定在哪條路上（上下重疊、沒比對到、沒 GPS）= (None, [])，停等就只靠模型。"""
    if self.reason == "off":
      return None
    if self._good_t is None or self._ambiguous:
      return None, []
    return self._now - self._good_t, [(k, o - self.odo) for _, o, k in self._all]

  @property
  def target_m(self) -> float:
    return NO_TARGET_M if self.cur is None else self.cur[1] - self.odo

  @property
  def kind(self) -> str:
    return "" if self.cur is None else self.cur[2]

  def _read_map(self, msg, valid, age, v, now):
    e = msg.e2eAhead
    if not valid:
      self._bad_why = "gps"
      return
    std_max = FUSED_STD_MAX_M if e.fused else RAW_STD_MAX_M
    if not (math.isfinite(e.horizontalStd) and e.horizontalStd <= std_max):
      self._bad_why = "gps"
      return
    if not e.matched:
      self._bad_why = "no_map"
      return
    self._good_t = now - age
    self.stacked = bool(e.ambiguous) or e.adjacentRoads > 0
    self.highway = str(e.highway)
    odo_at = self.odo - v * age   # 訊息那一刻的里程
    self._ambiguous = bool(e.ambiguous)
    self._all = [(int(t.id), odo_at + float(t.distance), str(t.kind)) for t in e.targets]
    self.targets = [t for t in self._all if t[2] != "junction" or (self.junctions and not e.ambiguous)]
    self.curves = [] if e.ambiguous else [(odo_at + float(c.distance), float(c.curvature)) for c in e.curves]
    self._read_camera(msg, e, odo_at)

  def _read_camera(self, msg, e, odo_at):
    self._road = (str(msg.roadName), str(msg.ref))
    c = e.camera
    if e.ambiguous or not c.id or c.limitKph <= 0:
      return
    new = (str(c.id), odo_at + float(c.distance), float(c.limitKph), min(float(c.sectionM), CAM_MAX_SECTION_M), bool(c.fast), self._road)
    # 目前這支：更新距離；正在通過 / 區間內：先保留；其他情況換成最近的
    if self.cam is not None and self.cam[0] != new[0]:
      d = self.cam[1] - self.odo
      if (self.cam_decider.active_id == self.cam[0] and d <= HOLD_WITHIN_M) or (self.cam[3] > 0 and d <= 0):
        return
    self.cam = new

  def _update_camera(self, dt, now, v, tol_kph, lost):
    if self.cam is not None:
      _, odo, _, section, _, road = self.cam
      d = odo - self.odo
      inside = section > 0 and d < 0
      # 區間內改走別條路（名稱和編號都不同）→ 放掉
      left = inside and not lost and any(self._road) and not any(a and a == b for a, b in zip(self._road, road, strict=True))
      self._cam_left_t = self._cam_left_t + dt if left else 0.0
      # 還沒到就失去比對、或已通過 → 放掉
      if d < -section - CameraDecider.exit_m(v) - 30.0 or self._cam_left_t > CAM_LEFT_ROAD_S or \
         (lost and self.cam_decider.active_id != self.cam[0]):
        self.cam = None
    if self.cam is None:
      self.cam_decider.update(dt, None, v, None, 0.0, 0.0, False, tol_kph)
      cid = limit = None
    else:
      cid, odo, limit, section, fast, _ = self.cam
      self.cam_decider.update(dt, odo - self.odo, v, cid, limit, section, fast, tol_kph)
    # 每支測速點警示一次
    if self.cam_decider.active and self.cam_decider.active_id == cid and cid != self._cam_alerted_id:
      self._cam_alerted_id = cid
      self._cam_alert_t = now
      self.cam_over = v * 3.6 > limit
      self.cam_alert = True
    elif self.cam_alert and (now - self._cam_alert_t > CAM_ALERT_S or self.cam is None):
      self.cam_alert = False

  def _pick(self):
    """選目前目標：通過中的舊目標保留到過 PASS_M，其他時候用最近的。"""
    cur = self.cur
    ahead = [t for t in self.targets if t[1] - self.odo >= -PASS_M]
    if cur is not None:
      cur = next((t for t in ahead if t[0] == cur[0]), cur)
      if -PASS_M <= cur[1] - self.odo <= HOLD_WITHIN_M:
        # 更近的新目標出現時不保留（例如剛換車道比對到平行路）
        nearer = [t for t in ahead if 0.0 < t[1] - self.odo < cur[1] - self.odo]
        return nearer[0] if nearer else cur
    ahead = [t for t in ahead if t[1] - self.odo > 0.0]
    return ahead[0] if ahead else None

  def update(self, enabled, msg, msg_mono_ns, msg_valid, now_s, v_ego, profile="mid", junctions=False, camera=False, cam_tol_kph=None, curve=None):
    """camera：測速照相功能（繁體中文版才有）；cam_tol_kph：None = 只警告，否則超過速限這麼多就切 e2e；
    curve：彎道距離選項，None = 關閉"""
    if not enabled:
      if self.reason != "off":
        self.reset()
      return
    self.junctions = junctions
    v = max(float(v_ego), 0.0)
    dt = 0.05 if self._last_t is None else min(max(now_s - self._last_t, 0.0), 0.5)
    self._last_t = now_s
    self.odo += v * dt
    self._now = now_s

    if msg is not None and msg_mono_ns and msg_mono_ns != self._last_msg_mono:
      self._last_msg_mono = msg_mono_ns
      age = min(max(now_s - msg_mono_ns * 1e-9, 0.0), 1.0)
      self._read_map(msg, msg_valid, age, v, now_s)

    lost = self._good_t is None or now_s - self._good_t > TARGET_KEEP_S
    if lost:
      self.targets, self._all, self.cur, self.stacked, self.curves = [], [], None, False, []
    else:
      self.cur = self._pick()

    d = None if self.cur is None else self.cur[1] - self.odo
    self.enter_m = enter_distance(v, profile)
    limit = MAX_KPH_HIGH if self.highway in HIGH_CLASSES and self.kind != "junction" else MAX_KPH
    self.decider.update(dt, d, v, None if self.cur is None else self.cur[0], self.stacked, limit, self.enter_m)

    self.curve_decider.update(dt, self.odo, v, self.curves, curve)
    if camera:
      self._update_camera(dt, now_s, v, cam_tol_kph, lost)
    elif self.cam is not None or self.cam_decider.active:
      self.cam = None
      self.cam_alert = False
      self.cam_decider.reset()

    if self.decider.command:
      self.reason = "on"
    elif lost:
      self.reason = self._bad_why
    elif self.decider.active:
      self.reason = "speed"
    elif d is None:
      self.reason = "none"
    elif self.stacked and v * 3.6 >= STACKED_KPH and d <= self.enter_m:
      self.reason = "stacked"
    else:
      self.reason = "far"
