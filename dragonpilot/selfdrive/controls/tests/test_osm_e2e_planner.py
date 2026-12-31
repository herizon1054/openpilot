"""動態 E2E（OSM）接到真正的 LongitudinalPlanner / plannerd 訂閱設定。"""
import time
import unittest
from unittest import mock

from opendbc.car.structs import car
from openpilot.cereal import messaging
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.controls.lib import longitudinal_planner as lp

V = 50 / 3.6


class FakeSM(dict):
  def __init__(self, target_m, accel_e2e=-1.0):
    names = ('carState', 'controlsState', 'selfdriveState', 'radarState', 'modelV2', 'vehicleParameters', 'liveMapDataSP')
    self.msgs = {n: messaging.new_message(n) for n in names}
    super().__init__({n: getattr(m, n) for n, m in self.msgs.items()})
    self.logMonoTime = dict.fromkeys(names, 0)
    self.valid = dict.fromkeys(names, True)
    self['carState'].vEgo = V
    self['carState'].vCruise = 50.0
    self['controlsState'].longControlState = 'pid'
    self['selfdriveState'].enabled = True
    m = self['modelV2']
    n = 33
    from openpilot.selfdrive.modeld.constants import ModelConstants
    t = ModelConstants.T_IDXS
    for f in (m.position, m.velocity, m.acceleration, m.orientation, m.orientationRate):
      f.x = f.y = f.z = [0.0] * n
      f.t = t
    m.position.x = [V * x for x in t]
    m.velocity.x = [V] * n
    for lead in m.init('leadsV3', 3):
      lead.x = lead.v = lead.a = [0.0] * 6
    m.action.desiredAcceleration = accel_e2e
    m.meta.init('disengagePredictions').brakePressProbs = [0.0] * 5
    self.target_m = target_m
    self.curve = None

  def tick(self, mono):
    self.logMonoTime['modelV2'] = self.logMonoTime['liveMapDataSP'] = mono
    e = self['liveMapDataSP'].e2eAhead
    e.matched, e.fused, e.horizontalStd = True, True, 1.0
    if self.target_m is not None:
      e.targets = [{'id': 7, 'distance': self.target_m, 'kind': 'signal'}]
    if self.curve:
      e.curves = [{'distance': self.curve[0], 'curvature': self.curve[1]}]

  def all_checks(self):
    return True


def run(target_m, osm=True, lbm=True, curve=None, curve_mode=0, big=False):
  CP = car.CarParams.new_message(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.2)
  sm = FakeSM(target_m)
  sm.curve = curve
  sm['modelV2'].big = big
  with mock.patch.dict(lp.DP_LON, {k: False for k in lp.DP_LON} | {'dp_lon_osm_e2e': osm, 'dp_lon_lbm': lbm}):
    p = lp.LongitudinalPlanner(CP, init_v=V)
    p._ts_params = mock.Mock(get=lambda k, **kw: curve_mode if k == 'dp_lon_osm_e2e_curve' else 1, get_bool=lambda k: False)
    mono = time.monotonic_ns()
    for _ in range(20):
      mono += 50_000_000
      sm.tick(mono)
      p.update(sm)
    pm = mock.Mock()
    p.publish(sm, pm)
  ext = {c.args[0]: c.args[1] for c in pm.send.call_args_list}['longitudinalPlanExt'].longitudinalPlanExt
  return p, ext


class TestPlanner(unittest.TestCase):
  def test_near_signal_is_pure_e2e(self):
    p, ext = run(60.0)
    self.assertEqual(p.lbm.blend_ratio, 1.0)
    self.assertLess(p.output_a_target, -0.9)
    self.assertTrue(ext.osmE2e.active)
    self.assertEqual(ext.osmE2e.reason, 'on')
    self.assertAlmostEqual(ext.osmE2e.targetM, 60.0, delta=1.0)

  def test_big_model_low_speed_is_pure_e2e(self):
    # 50 km/h、沒有號誌、煞車機率 0：小模型時 e2e 被稀釋掉，大模型時完整採用
    small, _ = run(None)
    big, _ = run(None, big=True)
    self.assertGreater(small.output_a_target, -0.3)
    self.assertLess(big.output_a_target, -0.8)

  def test_sharp_curve_is_pure_e2e(self):
    # 50 km/h、半徑 50 m = 0.39 g
    p, ext = run(None, curve=(40.0, -0.02), curve_mode=2)
    self.assertEqual(p.lbm.blend_ratio, 1.0)
    self.assertTrue(ext.osmE2e.active and ext.osmE2e.curveActive)
    self.assertAlmostEqual(ext.osmE2e.curveLatG, 0.393, delta=0.01)
    self.assertAlmostEqual(ext.osmE2e.curveM, 40.0, delta=1.0)
    for kw in ({'curve_mode': 0, 'curve': (40.0, 0.02)}, {'curve_mode': 2, 'curve': (40.0, 0.01)}):   # 關閉；半徑 100 m 只有 0.2 g
      self.assertFalse(run(None, **kw)[1].osmE2e.active, kw)

  def test_far_or_off_does_not_touch_lbm(self):
    for kw in ({'target_m': 250.0}, {'target_m': None}, {'target_m': 60.0, 'osm': False}):
      p, ext = run(**kw)
      self.assertLess(p.lbm.blend_ratio, 0.01, kw)
      self.assertGreater(p.output_a_target, -0.2, kw)
      self.assertFalse(ext.osmE2e.active, kw)

  def test_dead_map_does_not_invalidate_plan(self):
    osm = ['liveMapDataSP']
    with OpenpilotPrefix():
      sm = messaging.SubMaster(['modelV2'] + osm, poll='modelV2', ignore_alive=osm, ignore_avg_freq=osm, ignore_valid=osm)
    for f in (sm.alive, sm.freq_ok, sm.valid):
      f['modelV2'], f['liveMapDataSP'] = True, False
    self.assertTrue(sm.all_checks())
    from dragonpilot.selfdrive.selfdrived.osm import without_osm_procs
    self.assertEqual(without_osm_procs({'osm_mapd', 'gps_ins_fuser', 'modeld'}), {'modeld'})


if __name__ == "__main__":
  unittest.main()
