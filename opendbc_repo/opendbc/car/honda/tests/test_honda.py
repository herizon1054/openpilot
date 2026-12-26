import unittest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.fw_versions import match_fw_to_car
from opendbc.car.honda.fingerprints import FW_VERSIONS
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, HondaFlags
from opendbc.car.structs import CarParams


class TestHondaFingerprint(unittest.TestCase):
  def test_tja_bosch_only(self):
    for car_model in CAR:
      if car_model.config.flags & HondaFlags.BOSCH_TJA_CONTROL:
        assert car_model.config.flags & HondaFlags.BOSCH, "Nidec car found with TJA control"

  def test_odyssey_twn_without_radar_fw(self):
    # dp - TW/SG Odyssey sometimes only answers with EPS and SRS
    versions = FW_VERSIONS[CAR.HONDA_ODYSSEY_TWN]
    car_fw = [CarParams.CarFw(ecu=ecu, fwVersion=fw[0], address=addr, subAddress=0, brand="honda")
              for (ecu, addr, _), fw in versions.items() if ecu in (CarParams.Ecu.eps, CarParams.Ecu.srs)]
    assert len(car_fw) == 2
    exact, matches = match_fw_to_car(car_fw, "")
    assert exact and matches == {CAR.HONDA_ODYSSEY_TWN}

  def test_fit_4g_stock_long_has_no_stop_and_go(self):
    for op_long in (False, True):
      CP = CarInterface.get_params(CAR.HONDA_FIT_4G, gen_empty_fingerprint(), [], op_long, False, docs=False)
      assert CP.openpilotLongitudinalControl == op_long
      assert CP.autoResumeSng == op_long
      assert (CP.minEnableSpeed > 0) == (not op_long)
