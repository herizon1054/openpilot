import types
import unittest
from unittest import mock

from dragonpilot.selfdrive.ui.onroad import osm_e2e_badge as B


def osm(**kw):
  d = dict(active=False, targetM=-1000.0, kind="", reason="none", camActive=False, camM=-1000.0, camLimitKph=0.0, curveActive=False, curveM=-1000.0)
  return types.SimpleNamespace(**{**d, **kw})


class TestLabels(unittest.TestCase):
  def test_nothing_ahead(self):
    self.assertEqual(B.osm_labels(osm(), True), [])

  def test_order_distance_and_which_one_requests_e2e(self):
    o = osm(targetM=120.4, kind="signal", reason="far", camM=280.0, camLimitKph=50.0, curveM=230.0, curveActive=True, active=True)
    self.assertEqual([x[1:] for x in B.osm_labels(o, True)], [("120 m", False), ("280 m", False), ("230 m", True)])
    self.assertFalse(any(x[2] for x in B.osm_labels(o, False)))

  def test_range(self):
    self.assertEqual(len(B.osm_labels(osm(targetM=-15.0, kind="rail", reason="on"), True)), 1)
    self.assertEqual(B.osm_labels(osm(targetM=-25.0, kind="rail"), True), [])
    self.assertEqual(B.osm_labels(osm(camM=800.0, camLimitKph=50.0), True), [])
    self.assertEqual(B.osm_labels(osm(camM=-300.0, camLimitKph=50.0, camActive=True), True), [])   # 區間測速內


class TestIcon(unittest.TestCase):
  def run_badge(self, o, lbm=True, long=True, enabled=True, alka=False, alive=True, received=True):
    sm = mock.MagicMock()
    sm.alive = {"longitudinalPlanExt": alive}
    sm.__getitem__.side_effect = lambda k: {"longitudinalPlanExt": types.SimpleNamespace(osmE2e=o), "selfdriveState": types.SimpleNamespace(enabled=enabled),
                                             "controlsStateExt": types.SimpleNamespace(alkaArmed=alka)}[k]
    st = types.SimpleNamespace(sm=sm, started_time=1.0, has_longitudinal_control=long, received_since_started=lambda s: received,
                               params=types.SimpleNamespace(get_bool=lambda k: lbm))
    with mock.patch.object(B, "ui_state", st), mock.patch.object(B, "gui_app"):
      b = B.OsmE2eBadge()
      b.update()
    return b

  def test_only_while_e2e_really_applies(self):
    o = osm(active=True, targetM=60.0, kind="signal", reason="on")
    self.assertTrue(self.run_badge(o).e2e)
    self.assertTrue(self.run_badge(o, enabled=False, alka=True).e2e)   # 只開 ALKA
    for kw in ({"lbm": False}, {"long": False}, {"enabled": False}, {"lbm": False, "alka": True}):
      b = self.run_badge(o, **kw)
      self.assertFalse(b.e2e, kw)
      self.assertEqual(len(b.labels), 1)   # 距離照樣顯示
    for kw in ({"alive": False}, {"received": False}):
      self.assertEqual((self.run_badge(o, **kw).e2e, self.run_badge(o, **kw).labels), (False, []))
    self.assertEqual(self.run_badge(osm(targetM=60.0, kind="signal", reason="off")).labels, [])


if __name__ == "__main__":
  unittest.main()
