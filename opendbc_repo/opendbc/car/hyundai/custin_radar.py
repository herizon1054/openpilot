"""dp - Hyundai Custin 1st gen front radar (0x238 on bus 1).

從 dp0111pre-custin（0680518，資料來源 Henry Chen，henryopen/openpilot 的 radar_interface.py）移植。
只有帶 HyundaiFlags.CUSTIN_RADAR 的車（HYUNDAI_CUSTIN_1ST_GEN）會 import 本檔，其他 Hyundai/Kia/Genesis 完全走原本的
radar_interface.py。解析、門檻、濾波都和來源分支相同，刻意的分歧只有：
  - 獨立成一個檔案，不改寫共用的 RadarInterface._update()。
  - v1.0 schema：RadarPoint 的 measured / aRel / yvRel 已移到 deprecated，不再填。
  - 雷達沒有資料時（SILENT_UPDATES），和沒有雷達的車一樣以 20 Hz 送空的 RadarData，前車改由視覺提供。來源分支此時什麼都
    不送，radarTracks 斷訊會讓 radarState 失效並跳 commIssue。開 openpilot 縱向會關掉 0x7d0，所以這條路要能安全退回視覺。
  - 第一次收齊十個目標之前不報 canError（開機時第一批訊框可能只有後半段）。
"""
import statistics
from collections import deque

from opendbc.can import CANParser
from opendbc.car import Bus, structs
from opendbc.car.carlog import carlog
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.hyundai.values import DBC

# The Custin carries its track list at 0x238 on bus 1 rather than in the Mando 0x500 block.
# Fields were reverse engineered from this car's own logs, see opendbc/dbc/custin_radar.dbc.
# The thirty addresses are ten targets of three messages each, not thirty tracks: over twenty
# seconds of driving the valid-frame counts of 0x238 and 0x239 match exactly and the pattern
# repeats every third address, while the two companions swing across the full field where a
# real lateral offset would sit. Reading all thirty invented two targets for every real one.
# LONG_DIST is twelve bits. It was first read as ten, with the top two taken for a flag, so a car at 104 m came out as
# 1.6 m. Against the stock SCC beyond 103 m (58 Custin segments of commaCarSegments) the median error went from -102.1
# to +0.3 m with them included.
# LONG_DIST/LAT_DIST are a cartesian pair in metres. The lateral field was first read as an
# azimuth in degrees, one bit too wide: its lowest bit reads 1 in 90% of frames where a real
# data bit sits at 50%, and dropping it makes a stationary target's dy/dt match -yaw_rate*x
# (fitted slope 2.05 -> 1.13, r=0.89 over 341 samples taken while turning).
CUSTIN_RADAR_START_ADDR = 0x238
CUSTIN_RADAR_STRIDE = 3
CUSTIN_RADAR_TRACKS = 10
CUSTIN_RADAR_ADDRS = tuple(range(CUSTIN_RADAR_START_ADDR,
                                CUSTIN_RADAR_START_ADDR + CUSTIN_RADAR_STRIDE * CUSTIN_RADAR_TRACKS,
                                CUSTIN_RADAR_STRIDE))
CUSTIN_PRIMARY_ONLY = True  # see the comment in _update
CUSTIN_MIN_RANGE = 2.0      # below this is bumper clutter, and an empty slot reads zero
# except on the stock ACC's own pick, which carries neither. Over 2026-09-03 the primary
# slot read under two metres on 507 frames: 506 of them below 3 km/h, every one of those
# dead ahead within 0.2 m of centre with the score saturated, and exactly one at road speed
# - that one 2.5 m off to the side. It is the car we are stopped behind. Throwing it away
# left only vision, whose range on a stationary car at four metres swung between 3.3 and
# 14.8 m as motorcycles went past, and the planner crept at a gap that was not there.
CUSTIN_PRIMARY_MIN_RANGE = 0.5
CUSTIN_MAX_ABS_Y = 5.5      # this lane and the two beside it; roadside structure sits outside
CUSTIN_WINDOW = 12          # ~0.36 s of history at 33 Hz
CUSTIN_MIN_SAMPLES = 6
CUSTIN_MAX_GAP = 0.2        # seconds without an update before a slot is considered reused
CUSTIN_MIN_SCORE = 30       # the radar's own tracking score, 31 is saturated
CUSTIN_LANE_SCORE = 20      # a low score in our own lane is still a car, see _update
CUSTIN_LANE_HALF_WIDTH = 1.5  # metres, where a car we are following actually sits
CUSTIN_MIN_HITS = 8         # consecutive good frames before a track is handed over
# 對向來車不當前車（qingsimuxue99 的 Elantra 做法）。主目標約 6-7% 的時間速度為負，中位數 -7.5 m/s，
# 原廠 ACC 在這些時候只有 2-4% 有前車。前車倒車時也會被濾掉，改由視覺提供。
CUSTIN_MIN_V_ABS = -0.5     # m/s
CUSTIN_MAX_JUMP = 3.0       # metres of range jump that means a different object took the slot

# updates at card's 100 Hz without a complete radar frame (33 Hz) before reporting as a car without radar. Shorter than
# the 0.5 s after which radard would call radarTracks dead, and the same 0.3 s after which CANParser times a message out.
SILENT_UPDATES = 30


class CustinSlot:
  """Speed comes from the track's own V_ABS; range is averaged over a short window."""

  def __init__(self):
    self.hist: deque = deque(maxlen=CUSTIN_WINDOW)

  def reset(self):
    self.hist.clear()

  def update(self, t, d_rel, v_abs) -> bool:
    """-> True when a different object has taken the slot."""
    swapped = bool(self.hist) and (t - self.hist[-1][0] > CUSTIN_MAX_GAP
                                   or abs(d_rel - self.hist[-1][1]) > CUSTIN_MAX_JUMP)
    if swapped:
      self.hist.clear()
    self.hist.append((t, d_rel, v_abs))
    return swapped

  def solve(self, v_ego):
    """-> (dRel, vRel) or None, with vRel taken from the radar rather than from the range.

    Differentiating range over this window used to supply vRel, and it reads about 1.5 m of
    measurement noise on a target 30 m out: over a third of a second that is several m/s of
    speed that is not there. Measured against a centred +-1.5 s fit of the range, on the one
    target radard follows, with a slow or stopped car ahead: differentiating called it
    'opening' by more than 2 m/s on 5.1% of frames, which is the planner being told to
    accelerate towards a stationary car. Reading V_ABS does that on none of them, and its
    p90 error is 1.26 m/s against 3.03. Lengthening the window instead only trades the
    error for lag (0.9 s: 2.2% opening, but 8.5% falsely closing against 7.1%).

    The median rejects the odd bad frame; a range that does not move still counts as valid
    and just reports the speed the radar gives it.
    """
    if not self.hist:
      return None
    v_rel = statistics.median([p[2] for p in self.hist]) - v_ego
    if len(self.hist) < CUSTIN_MIN_SAMPLES:
      return self.hist[-1][1], v_rel
    ts = [p[0] for p in self.hist]
    ds = [p[1] for p in self.hist]
    n = len(ts)
    mean_t = sum(ts) / n
    mean_d = sum(ds) / n
    return mean_d + v_rel * (ts[-1] - mean_t), v_rel


class CustinRadar:
  def __init__(self, CP):
    self.CP = CP
    self.rcp = CANParser(DBC[CP.carFingerprint][Bus.radar], [(f"RADAR_TRACK_{addr:x}", 33) for addr in CUSTIN_RADAR_ADDRS], 1)
    # The Custin track list only carries each target's absolute speed, so the car's own
    # speed has to come off the powertrain bus to turn that into a relative speed.
    self.scp = CANParser(DBC[CP.carFingerprint][Bus.pt], [("WHL_SPD11", 50)], 0)
    self.trigger_msg = CUSTIN_RADAR_ADDRS[-1]
    self.updated_messages: set[int] = set()
    self.v_ego = 0.
    self.frame_time = 0.

    self.pts: dict[int, structs.RadarData.RadarPoint] = {}
    self.track_id = 0
    self.slots = {addr: CustinSlot() for addr in CUSTIN_RADAR_ADDRS}
    self.hits: dict[int, int] = dict.fromkeys(CUSTIN_RADAR_ADDRS, 0)
    # every track, where the published points are only what radard may follow (for debugging / a future display)
    self.all_points: list = []

    self.frame = 0
    self.last_report = 0
    self.seen_valid = False
    self.silent = False

  def update(self, can_strings):
    self.frame += 1
    self.updated_messages.update(self.rcp.update(can_strings))
    self.scp.update(can_strings)

    if can_strings:
      self.frame_time = can_strings[-1][0] * 1e-9

    whl = self.scp.vl["WHL_SPD11"]
    speeds = (whl["WHL_SPD_FL"], whl["WHL_SPD_FR"], whl["WHL_SPD_RL"], whl["WHL_SPD_RR"])
    self.v_ego = sum(speeds) / 4. * CV.KPH_TO_MS * self.CP.wheelSpeedFactor

    if self.trigger_msg in self.updated_messages:
      ret = self._update()
      self.updated_messages.clear()
      self.last_report = self.frame
      self.silent = False
      return ret

    if self.frame - self.last_report < SILENT_UPDATES:
      return None

    if not self.silent:
      carlog.warning("Custin radar: no data on bus 1, leads come from vision")
      self.silent = True
      self._reset()  # a radar that comes back has to earn CUSTIN_MIN_HITS again
    return structs.RadarData() if self.frame % 5 == 0 else None  # RadarInterfaceBase's radarless 20 Hz

  def _reset(self):
    self.updated_messages.clear()
    self.pts.clear()
    self.all_points = []
    for addr, slot in self.slots.items():
      slot.reset()
      self.hits[addr] = 0

  def _update(self):
    ret = structs.RadarData()
    if self.rcp.can_valid:
      self.seen_valid = True
    elif self.seen_valid:
      ret.errors.canError = True

    # 0x238 is the target the car's own ACC has locked onto, and it tracks the stock ACC's
    # reported distance to 0.10 m. The rest of the list is raw, and a guardrail scanned
    # along its length holds a steady range at a lane's worth of lateral offset: radard
    # reads that as a car keeping station ahead and picks it over the real one, which
    # measured worse than vision alone. So the whole list is decoded, kept in all_points
    # for watching the lanes beside us, while radard is handed the primary target alone.
    for addr in CUSTIN_RADAR_ADDRS:
      msg = self.rcp.vl[f"RADAR_TRACK_{addr:x}"]

      if addr not in self.pts:
        self.pts[addr] = structs.RadarData.RadarPoint()
        self.pts[addr].trackId = self.track_id
        self.track_id += 1

      rng = msg['LONG_DIST']
      y_rel = -msg['LAT_DIST']
      x_rel = rng
      slot = self.slots[addr]

      # STATE does not tell targets from scenery here, and a guardrail read along its
      # length looks like a car at our own speed, so gate on range and lateral offset.
      # the primary target is the car's own pick, so it is not second-guessed on offset
      primary = addr == CUSTIN_RADAR_ADDRS[0]
      floor = CUSTIN_PRIMARY_MIN_RANGE if primary else CUSTIN_MIN_RANGE
      # SCORE is not a measure of how good a reading is. Measured against everything
      # else on the target over 23592 frames (2026-09-11), it tracks lateral offset and
      # track age instead: a saturated 31 sits 0.47 m off centre and has been held for
      # 234 frames, while 1-19 sits at 5.77 m and is seven frames old. Among targets
      # 20-45 m out and within 1.5 m of centre, a below-gate score is no less steady
      # frame to frame than a saturated one (0.100 vs 0.200 m). The 30 floor blinded the
      # planner for 2.2 s on 2026-09-11 13:42 as the lead braked from 40 to 16 km/h while
      # SCORE dithered 28-31. Do not simply lower the floor: 51.5% of the frames it rejects
      # sit more than 2 m off centre (guardrail and next-lane traffic). Lateral offset is the
      # radar's own steady reading (0.045 m of jitter), so let that decide what counts as ours.
      in_lane = abs(y_rel) < CUSTIN_LANE_HALF_WIDTH
      score_ok = (msg['SCORE'] >= CUSTIN_MIN_SCORE
                  or (in_lane and msg['SCORE'] >= CUSTIN_LANE_SCORE))
      keep = (rng > floor and score_ok and msg['V_ABS'] > CUSTIN_MIN_V_ABS
              and (primary or abs(y_rel) < CUSTIN_MAX_ABS_Y))
      if keep:
        # 0x238 is whichever target the stock ACC has chosen, not a fixed slot, so it
        # changes car without saying so. The range history is thrown away on a jump, and
        # the track id has to change with it, or radard sees one car teleporting (behind
        # two motorcycles on 2026-09-02 the lead moved 9.0 -> 5.5 m in a frame). The Kalman
        # filter's speed, the preferred-track match and the MPC's obstacle all build on it.
        if slot.update(self.frame_time, x_rel, msg['V_ABS']):
          self.pts[addr].trackId = self.track_id
          self.track_id += 1
        self.hits[addr] = min(self.hits[addr] + 1, CUSTIN_MIN_HITS)
      else:
        slot.reset()
        self.hits[addr] = 0

      fit = slot.solve(self.v_ego)
      valid = fit is not None and self.hits[addr] >= CUSTIN_MIN_HITS
      if valid:
        self.pts[addr].dRel, self.pts[addr].vRel = fit
        self.pts[addr].yRel = y_rel
      else:
        del self.pts[addr]

    self.all_points = list(self.pts.values())
    if CUSTIN_PRIMARY_ONLY:
      primary_pt = self.pts.get(CUSTIN_RADAR_ADDRS[0])
      ret.points = [primary_pt] if primary_pt is not None else []
    else:
      ret.points = self.all_points
    return ret
