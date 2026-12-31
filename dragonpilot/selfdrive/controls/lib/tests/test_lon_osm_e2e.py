import types
import unittest

from dragonpilot.selfdrive.controls.lib.lon_osm_e2e import NO_TARGET_M, CameraDecider, CurveDecider, OsmE2E, enter_distance

DT = 0.05


class Road:
  """直路：號誌放在固定里程，照 osm_mapd 的格式每幀給前方目標。"""
  def __init__(self, signals, highway="secondary", start=0.0, std=2.0, fused=True):
    self.signals = signals           # [(id, 里程, kind)]
    self.x = start
    self.t = 100.0
    self.highway, self.std, self.fused = highway, std, fused
    self.ambiguous, self.adjacent, self.matched, self.valid, self.publish = False, 0, True, True, True
    self.mono = 0
    self.e = OsmE2E()
    self.msg = None
    self.cams = []                   # [(id, 里程, 速限, 區間長度, fast)]
    self.road = ("中山路", "")
    self.curves = []                 # [(里程, 曲率)]

  def step(self, kph, profile="mid", enabled=True, junctions=False, **kw):
    v = kph / 3.6
    self.t += DT
    self.x += v * DT
    if self.publish:
      self.mono = int(self.t * 1e9)
      tg = [types.SimpleNamespace(id=i, distance=s - self.x, kind=k) for i, s, k in self.signals if 0 <= s - self.x <= 320]
      cam = next(((i, s - self.x, *r) for i, s, *r in self.cams if 5 < s - self.x < 1000), ("", 0.0, 0.0, 0.0, False))
      self.msg = types.SimpleNamespace(roadName=self.road[0], ref=self.road[1], e2eAhead=types.SimpleNamespace(
        matched=self.matched, ambiguous=self.ambiguous, adjacentRoads=self.adjacent, highway=self.highway,
        horizontalStd=self.std, fused=self.fused, targets=tg if self.matched else [],
        curves=[types.SimpleNamespace(distance=c - self.x, curvature=k) for c, k in self.curves if self.matched and 0 <= c - self.x <= 700],
        camera=types.SimpleNamespace(**dict(zip(('id', 'distance', 'limitKph', 'sectionM', 'fast'), cam, strict=True)))))
    self.e.update(enabled, self.msg, self.mono, self.valid, self.t, v, profile, junctions, **kw)
    return self.e.active

  def run(self, kph, until, **kw):
    """開到里程 until，回傳 active 改變的里程 [(里程, active)]"""
    out, last = [], self.e.active
    while self.x < until:
      a = self.step(kph, **kw)
      if a != last:
        out.append((self.x, a))
        last = a
    return out


class TestEnterDistance(unittest.TestCase):
  def test_opview_formula_without_latency_and_reaction_time(self):
    # 煞停距離 v²/2a + 停止線 10 m（上限 100 / 110 m）和 40～90 km/h 距離表取大的；沒有任何「車速 × 秒數」
    for profile, table in (("short", {40: 51, 50: 74, 70: 112, 90: 160, 100: 160}),
                           ("mid", {40: 61, 50: 90, 70: 122, 90: 170, 100: 170}),
                           ("long", {40: 62, 50: 96, 70: 189, 90: 300, 100: 300})):
      for kph, m in table.items():
        self.assertAlmostEqual(enter_distance(kph / 3.6, profile), m, delta=0.6, msg=f'{profile} {kph}')

  def test_long_capped_and_never_shorter_than_mid(self):
    for kph in range(0, 131, 5):
      d = enter_distance(kph / 3.6, "long")
      self.assertGreaterEqual(d, enter_distance(kph / 3.6, "mid") - 1e-9)
      self.assertLessEqual(d, 300.0)


class TestOsmE2E(unittest.TestCase):
  def test_enter_and_release_10m_after(self):
    for kph in (30, 50, 70):
      r = Road([(1, 500.0, "signal")])
      ev = r.run(kph, 700)
      self.assertEqual([a for _, a in ev], [True, False], kph)
      v = kph / 3.6
      self.assertAlmostEqual(500 - ev[0][0], enter_distance(v), delta=v * DT + 0.1)   # 進入距離內當幀就切
      self.assertAlmostEqual(ev[1][0] - 500, 10 + v * 0.5, delta=v * 0.15 + 1)
      self.assertEqual(r.e.target_m, NO_TARGET_M)

  def test_next_signal_far_releases_near_continues(self):
    far = Road([(1, 500.0, "signal"), (2, 790.0, "signal")]).run(50, 900)
    self.assertEqual([a for _, a in far], [True, False, True, False])
    near = Road([(1, 500.0, "signal"), (2, 590.0, "signal")]).run(50, 700)
    self.assertEqual([a for _, a in near], [True, False])
    self.assertGreater(near[1][0], 600)

  def test_speed_caps(self):
    self.assertEqual(Road([(1, 500.0, "signal")]).run(85, 700), [])
    self.assertEqual(len(Road([(1, 500.0, "signal")], highway="trunk").run(85, 700)), 2)
    self.assertEqual(Road([(1, 500.0, "signal")], highway="trunk").run(95, 700), [])

  def test_below_the_speed_cap_at_once_but_not_back_and_forth(self):
    r = Road([(1, 500.0, "signal")])
    r.run(85, 400)
    self.assertFalse(r.e.active)
    self.assertTrue(r.step(79))        # 距離內、降到上限以下：當幀就切
    for kph in (81, 79) * 20:          # 車速在上限附近跳動：不跟著跳
      self.assertTrue(r.step(kph))

  def test_released_3_kph_above_the_speed_cap(self):
    for cap, attrs in ((80, {}), (90, {"highway": "trunk"}), (70, {"ambiguous": True}), (70, {"adjacent": 1})):
      with self.subTest(cap=cap, **attrs):
        r = Road([(1, 2000.0, "signal")])
        for k, v in attrs.items():
          setattr(r, k, v)
        r.run(cap - 1, 1900)
        self.assertTrue(r.e.active)
        for kph in (cap + 2, cap - 1) * 2:              # 在上限附近慢慢來回，各 0.75 秒
          for _ in range(15):
            r.x = 1900.0                               # 固定距離，只看車速
            self.assertTrue(r.step(kph))
        for _ in range(12):
          r.x = 1900.0
          r.step(cap + 4)
        self.assertFalse(r.e.active)
        for _ in range(20):                            # 交回後要回到上限以下才再切
          r.x = 1900.0
          self.assertFalse(r.step(cap + 2))
        r.x = 1900.0
        self.assertTrue(r.step(cap - 1))

  def test_one_frame_without_the_signal_does_not_release(self):
    r = Road([(1, 500.0, "signal")])
    r.run(50, 450)
    signals, r.signals = r.signals, []
    self.assertTrue(r.step(50))
    r.signals = signals
    self.assertTrue(r.step(50))

  def test_stacked_or_adjacent_needs_below_70(self):
    for attr in ("ambiguous", "adjacent"):
      r = Road([(1, 500.0, "signal")])
      setattr(r, attr, 1)
      self.assertEqual(r.run(75, 700), [], attr)
      r = Road([(1, 500.0, "signal")])
      setattr(r, attr, 1)
      self.assertEqual(len(r.run(60, 700)), 2, attr)

  def test_rail_crossing(self):
    r = Road([(1, 500.0, "rail")])
    r.run(50, 450)
    self.assertTrue(r.e.active)
    self.assertEqual(r.e.kind, "rail")

  def test_junctions_only_when_enabled(self):
    def ev(kph, **kw):
      attrs = {k: kw.pop(k) for k in ("ambiguous",) if k in kw}
      r = Road([(1, 500.0, "junction")], highway="trunk")
      for k, v in attrs.items():
        setattr(r, k, v)
      return r.run(kph, 700, **kw)
    self.assertEqual(ev(50), [])
    self.assertEqual(len(ev(50, junctions=True)), 2)
    self.assertEqual(ev(50, junctions=True, ambiguous=True), [])
    self.assertEqual(ev(85, junctions=True), [])   # 省道放寬到 90 只給號誌 / 平交道

  def test_waiting_at_red_light_keeps(self):
    r = Road([(1, 500.0, "signal")])
    r.run(50, 495)
    for _ in range(20 * 90):
      self.assertTrue(r.step(0))

  def test_map_dropout_dead_reckons_then_gives_up(self):
    r = Road([(1, 500.0, "signal")])
    r.run(50, 450)
    r.publish = False
    ev = r.run(50, 600)
    self.assertEqual([a for _, a in ev], [False])
    self.assertAlmostEqual(ev[0][0], 510 + 50 / 3.6 * 0.5, delta=3)   # 照車速推算到通過
    r = Road([(1, 500.0, "signal")])
    r.run(50, 490)
    r.publish = False
    n = 0
    while r.step(0) and n < 1000:                                      # 停著、地圖程式掛掉：8 s 後放掉
      n += 1
    self.assertAlmostEqual(n * DT, 8.5, delta=0.3)
    self.assertEqual(r.e.target_m, NO_TARGET_M)

  def test_bad_position_never_enters(self):
    for kw, valid in (({"std": 20.0}, True), ({"std": 30.0, "fused": False}, True), ({"std": float("nan")}, True), ({}, False)):
      r = Road([(1, 500.0, "signal")], **kw)
      r.valid = valid
      self.assertEqual(r.run(50, 700), [], kw)
      self.assertEqual(r.e.reason, "gps")

  def test_turning_onto_another_road_drops_old_target(self):
    r = Road([(1, 500.0, "signal")])
    r.run(50, 420)
    self.assertTrue(r.e.active)
    r.signals = []
    ev = r.run(50, 480)
    self.assertEqual([a for _, a in ev], [False])
    self.assertLess(ev[0][0], 432)

  def test_message_age_is_compensated(self):
    r = Road([(1, 500.0, "signal")])
    r.run(72, 300)
    msg = types.SimpleNamespace(e2eAhead=types.SimpleNamespace(
      matched=True, ambiguous=False, adjacentRoads=0, highway="", horizontalStd=2.0, fused=True,
      targets=[types.SimpleNamespace(id=9, distance=100.0, kind="signal")], curves=[], camera=types.SimpleNamespace(id="", limitKph=0.0)),
      roadName="", ref="")
    r.e.update(True, msg, int((r.t + DT - 0.5) * 1e9), True, r.t + DT, 20.0)
    self.assertAlmostEqual(r.e.target_m, 90.0, delta=0.1)

  def test_disabled(self):
    r = Road([(1, 500.0, "signal")])
    r.run(50, 480)
    self.assertFalse(r.step(50, enabled=False))
    self.assertEqual(r.e.reason, "off")


class TestJunctionPrior(unittest.TestCase):
  """紅綠燈停等的路口先驗：原本由手機 opview 給"""
  def test_prior(self):
    r = Road([(1, 500.0, "junction")])
    self.assertIsNone(r.e.junction_prior())                    # 沒開
    r.run(60, 400)
    age, nodes = r.e.junction_prior()
    self.assertLess(age, 0.1)
    self.assertEqual(nodes[0][0], "junction")                  # 和「沒標號誌的路口也切」開關無關
    self.assertAlmostEqual(nodes[0][1], 500 - r.x, delta=0.1)
    r.ambiguous = True
    r.step(60)
    self.assertEqual(r.e.junction_prior(), (None, []))         # 不確定在哪條路：停等只靠模型

  def test_goes_stale(self):
    r = Road([(1, 500.0, "signal")])
    r.run(60, 300)
    r.matched = False
    for _ in range(60):
      r.step(0)
    self.assertGreater(r.e.junction_prior()[0], 2.0)           # > OPVIEW_FRESH_S


class TestSpeedCamera(unittest.TestCase):
  def drive(self, kph, tol, section=0.0, limit=60.0, until=1200, fast=False, at=600.0, **attrs):
    r = Road([])
    r.cams = [("c1", at, limit, section, fast)]
    for k, v in attrs.items():
      setattr(r, k, v)
    ev, alerts, last, la = [], [], False, False
    while r.x < until:
      a = r.step(kph(r.x) if callable(kph) else kph, camera=True, cam_tol_kph=tol)
      if a != last:
        ev.append((r.x, a))
      if r.e.cam_alert and not la:
        alerts.append((r.x, r.e.cam_over))
      last, la = a, r.e.cam_alert
    return ev, alerts

  def test_enter_distance_matches_opview_without_latency(self):
    # opview CameraDecider.enterM：車速 × 2.0（延遲，這裡沒有）+ (v² − vl²) / 1.6 + vl × 1，上限 600 / 300 m
    for kph, limit in ((70, 60), (110, 100), (50, 50)):
      v, vl = kph / 3.6, limit / 3.6
      self.assertAlmostEqual(CameraDecider.enter_m(v, limit, True), (v * v - vl * vl) / 1.6 + vl, places=6)
    self.assertEqual(CameraDecider.enter_m(180 / 3.6, 50, False), 300.0)
    self.assertEqual(CameraDecider.enter_m(180 / 3.6, 50, True), 600.0)

  def test_off_only_alerts_once_at_any_speed(self):
    for kph, over in ((50, False), (75, True)):
      ev, alerts = self.drive(kph, None)
      self.assertEqual(ev, [])
      self.assertEqual([o for _, o in alerts], [over])
      self.assertLess(alerts[0][0], 600 - kph / 3.6 * 4.5)      # 至少提前約 5 秒

  def test_tolerance(self):
    self.assertEqual(self.drive(64, 5)[0], [])                 # 沒超過 65
    self.assertEqual(len(self.drive(66, 5)[0]), 2)
    self.assertEqual(self.drive(69, 10)[0], [])
    self.assertEqual(len(self.drive(71, 10)[0]), 2)
    self.assertEqual(self.drive(74, 15)[0], [])
    self.assertEqual(len(self.drive(76, 15)[0]), 2)

  def test_at_once_and_not_back_and_forth(self):
    enter = CameraDecider.enter_m(76 / 3.6, 70, False)
    n = [0]
    def kph(x):                                        # 車速在觸發速度 70 上下跳動
      n[0] += 1
      return 76 if x < 600 - enter + 2 else (69, 71)[n[0] % 2]
    ev, _ = self.drive(kph, 10)
    self.assertEqual([a for _, a in ev], [True, False])
    self.assertAlmostEqual(ev[0][0], 600 - enter, delta=76 / 3.6 * DT + 0.1)
    n[0] = 0
    ev, _ = self.drive(lambda x: kph(x) if x < 1400 else 60, 10, section=1000.0, until=2200)   # 區間內也一樣
    self.assertEqual([a for _, a in ev], [True, False])

  def test_holds_until_passed_even_after_slowing(self):
    ev, alerts = self.drive(lambda x: 80 if x < 520 else 50, 5)
    self.assertEqual([a for _, a in ev], [True, False])
    self.assertLess(ev[0][0], 540)
    self.assertGreater(ev[1][0], 600 + 3 * 50 / 3.6 - 1)
    self.assertEqual(len(alerts), 1)

  def test_average_speed_zone(self):
    speed = lambda x: 90 if x < 900 or x > 1500 else 60
    ev, _ = self.drive(speed, 5, section=2000.0, until=3200)
    self.assertEqual([a for _, a in ev], [True, False, True, False])   # 降速交回、區間內再超速再切、出區間交回
    self.assertTrue(900 < ev[1][0] < 960 and 1500 < ev[2][0] < 1560)
    self.assertAlmostEqual(ev[3][0], 2600 + 3 * 25 + 12, delta=8)

  def test_leaving_zone_road(self):
    r = Road([])
    r.cams = [("c1", 300.0, 60.0, 5000.0, False)]
    r.run(90, 800, camera=True, cam_tol_kph=5)
    self.assertTrue(r.e.active)
    r.road = ("民生路", "")
    ev = r.run(90, 1100, camera=True, cam_tol_kph=5)
    self.assertEqual([a for _, a in ev], [False])

  def test_ambiguous_layer_ignores_camera(self):
    self.assertEqual(self.drive(90, 5, ambiguous=True), ([], []))

  def test_not_available_outside_traditional_chinese(self):
    r = Road([])
    r.cams = [("c1", 300.0, 60.0, 0.0, False)]
    self.assertEqual(r.run(90, 600), [])
    self.assertIsNone(r.e.cam)


class TestCurve(unittest.TestCase):
  """規則同 opview osm_curve.dart CurveDecider；期望值取自 opview test/osm_mapd_port_test.dart（扣掉延遲）"""
  BEND = [(600.0 + 5 * i, 0.01) for i in range(20)]   # 半徑 100 m，600～695 m

  def drive(self, kph, curve="mid", points=None, until=1000, **attrs):
    r = Road([])
    r.curves = self.BEND if points is None else points
    for k, v in attrs.items():
      setattr(r, k, v)
    ev, last = [], False
    while r.x < until:
      a = r.step(kph(r.x) if callable(kph) else kph, curve=curve)
      if a != last:
        ev.append((r.x, a))
      last = a
    return ev

  def test_enter_distance(self):
    lead = 25 + (625 - 200) / 1.6                                       # 90 km/h 進半徑 100 m（建議 51 km/h）
    for profile, m in (("short", 0.6 * lead), ("mid", lead), ("long", 1.5 * lead)):
      self.assertAlmostEqual(CurveDecider.enter_m(25, 0.01, profile), m, places=6)
    self.assertEqual([CurveDecider.enter_m(40, 0.02, p) for p in ("short", "mid", "long")], [240.0, 400.0, 600.0])

  def test_lateral_g_threshold(self):
    self.assertAlmostEqual(CurveDecider.LAT_ACCEL_MAX, 3.4323, places=3)
    for radius, kph in ((50, 47.2), (100, 66.7), (200, 94.3)):          # 0.35 g 的車速
      pts = [(600.0 + 5 * i, -1 / radius) for i in range(20)]           # 右彎也一樣
      self.assertEqual(self.drive(kph - 1, points=pts), [])
      self.assertEqual([a for _, a in self.drive(kph + 1, points=pts)], [True, False])

  def test_switches_before_and_holds_through(self):
    ev = self.drive(lambda x: 90 if x < 400 else 40)                    # 彎前就減到很慢：照樣維持到過彎
    self.assertEqual([a for _, a in ev], [True, False])
    self.assertAlmostEqual(ev[0][0], 600 - 290.6, delta=25 * DT + 0.5)   # 當幀就切
    self.assertGreater(ev[1][0], 600)
    ev = self.drive(90)
    self.assertAlmostEqual(ev[1][0], 695 + 10 + 25 * 0.5, delta=3)

  def test_not_back_and_forth_at_the_threshold(self):
    n = [0]
    def kph(x):                                        # 0.35 g = 66.7 km/h
      n[0] += 1
      return (66, 68)[n[0] % 2]
    self.assertEqual([a for _, a in self.drive(kph)], [True, False])

  def test_profiles_switch_in_order(self):
    on = [self.drive(90, p)[0][0] for p in ("long", "mid", "short")]
    self.assertEqual(on, sorted(on))
    self.assertGreater(on[2] - on[0], 200)

  def test_off_stacked_or_unmatched(self):
    self.assertEqual(self.drive(90, None), [])
    self.assertEqual(self.drive(90, ambiguous=True), [])
    self.assertEqual(self.drive(90, matched=False), [])


class TestCurveDistanceShown(unittest.TestCase):
  def test_hold_distance_after_slowing_down(self):
    o = OsmE2E()
    self.assertEqual(o.curve_m, -1000.0)
    o.odo = 100.0
    c = o.curve_decider
    c.crit = (180.0, 0.02)
    self.assertEqual(o.curve_m, 80.0)
    c.crit, c.active, c._hold_odo = None, True, 160.0
    self.assertEqual(o.curve_m, 60.0)
    c.active = False
    self.assertEqual(o.curve_m, -1000.0)


if __name__ == "__main__":
  unittest.main()
