"""dp - Hyundai Custin: lead car on the dash with openpilot longitudinal (SCC11/SCC14)."""
import unittest
from types import SimpleNamespace
from unittest import mock

from opendbc.can import CANPacker, CANParser
from opendbc.car import gen_empty_fingerprint
from opendbc.car.hyundai import hyundaican
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR

OBJ = ("ObjValid", "ACC_ObjStatus", "ACC_ObjDist", "ACC_ObjRelSpd", "ObjGap", "ObjDistStat")


def commands(candidate, mode, dist, rel_speed=0., visible=True, v_ego=20., enabled=True):
  CP = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], alpha_long=True, is_release=False, docs=False)
  hud = SimpleNamespace(leadDistanceBars=2, leadVisible=visible, leadDistance=dist, leadRelSpeed=rel_speed)
  with mock.patch.object(hyundaican, "CUSTIN_DASH_LEAD", mode):
    return hyundaican.create_acc_commands(CANPacker("hyundai_can_generated"), enabled, -1., 1., 0, hud, 50, False, False, False, CP, v_ego=v_ego)


def decode(msgs):
  parser = CANParser("hyundai_can_generated", [("SCC11", 50), ("SCC14", 50)], 0)
  parser.update([0, msgs])
  vl = {**parser.vl["SCC14"], **parser.vl["SCC11"]}
  return tuple(round(vl[s], 2) for s in OBJ)


class TestCustinDashLead(unittest.TestCase):
  CUSTIN = CAR.HYUNDAI_CUSTIN_1ST_GEN

  def test_cluster_only(self):
    # steps at 20 m/s: 26, 30 and 44 m, ObjDistStat at 54 m
    for dist, gap, stat in ((12.6, 2, 2), (28., 3, 2), (35., 4, 2), (50., 5, 2), (120., 5, 1)):
      self.assertEqual(decode(commands(self.CUSTIN, 1, dist)), (1, 1, 1, 0, gap, stat))
    self.assertEqual(decode(commands(self.CUSTIN, 1, 12.6, v_ego=3.)), (1, 1, 1, 0, 5, 2))  # closer at low speed
    self.assertEqual(decode(commands(self.CUSTIN, 1, 35., enabled=False)), (1, 1, 1, 0, 0, 0))  # as stock: not in standby
    self.assertEqual(decode(commands(self.CUSTIN, 1, 0.)), (0, 1, 1, 0, 0, 0))

  def test_real_lead(self):
    self.assertEqual(decode(commands(self.CUSTIN, 2, 12.6, -3.)), (1, 1, 12, -3, 2, 2))
    self.assertEqual(decode(commands(self.CUSTIN, 2, 300., -200.)), (1, 1, 204, -170, 5, 1))
    self.assertEqual(decode(commands(self.CUSTIN, 2, 0.)), (0, 0, 0, 0, 0, 0))

  def test_off_and_other_cars_send_the_fixed_lead(self):
    for candidate, mode in ((self.CUSTIN, 0), (CAR.HYUNDAI_SONATA, 1), (CAR.HYUNDAI_SONATA, 2)):
      self.assertEqual(decode(commands(candidate, mode, 55., -3.)), (1, 1, 1, 0, 2, 0))
      self.assertEqual(decode(commands(candidate, mode, 0., visible=False)), (1, 1, 1, 0, 0, 0))

  def test_message_order_is_unchanged(self):
    self.assertEqual([m[0] for m in commands(self.CUSTIN, 1, 20.)][:3], [0x420, 0x421, 0x389])


if __name__ == "__main__":
  unittest.main()
