"""Unit tests for rf_models.py - run with:  python3 -m unittest -v test_rf_models"""
import math
import unittest

import rf_models as rf


class TestPropagation(unittest.TestCase):
    def test_hata_urban_reference_value(self):
        # 900 MHz, hb = 30 m, hm = 1.5 m, d = 1 km (hand calculation: 126.4 dB)
        self.assertAlmostEqual(rf.hata_urban_db(900, 30, 1.5, 1.0), 126.39, delta=0.05)

    def test_environment_ordering(self):
        args = (900, 30, 1.5, 2.0)
        self.assertGreater(rf.hata_urban_db(*args), rf.hata_suburban_db(*args))
        self.assertGreater(rf.hata_suburban_db(*args), rf.hata_open_db(*args))

    def test_path_loss_grows_with_distance_and_decreases_with_height(self):
        self.assertGreater(rf.hata_urban_db(900, 30, 1.5, 3.0), rf.hata_urban_db(900, 30, 1.5, 1.0))
        self.assertLess(rf.hata_urban_db(900, 60, 1.5, 2.0), rf.hata_urban_db(900, 30, 1.5, 2.0))

    def test_range_inverts_model(self):
        pl = rf.hata_urban_db(947, 35, 1.5, 0.8)
        d = rf.range_for_path_loss_km(rf.hata_urban_db, 947, 35, 1.5, pl)
        self.assertAlmostEqual(d, 0.8, places=3)


class TestCellularGeometry(unittest.TestCase):
    def test_cluster_sizes(self):
        self.assertEqual(rf.cluster_size(2, 0), 4)
        self.assertEqual(rf.cluster_size(2, 1), 7)
        self.assertEqual(rf.cluster_size(2, 2), 12)

    def test_reuse_ratio(self):
        self.assertAlmostEqual(rf.reuse_ratio(7), 4.583, places=3)

    def test_classic_cir_for_n7(self):
        self.assertAlmostEqual(rf.cir_db(7, 4.0, 6), 18.66, delta=0.01)

    def test_hex_area(self):
        self.assertAlmostEqual(rf.hex_area_km2(1.0), 2.598, places=3)


class TestTrafficAndChannels(unittest.TestCase):
    def test_erlang_b_tables(self):
        self.assertAlmostEqual(rf.erlang_b(10, 10), 0.2146, places=3)
        self.assertAlmostEqual(rf.erlang_b(5, 10), 0.0184, places=3)

    def test_capacity_inverse(self):
        a = rf.erlang_capacity(20, 0.02)
        self.assertAlmostEqual(rf.erlang_b(a, 20), 0.02, places=4)

    def test_arfcn_mapping(self):
        self.assertEqual(rf.arfcn_uplink_mhz(1), 890.2)
        self.assertEqual(rf.arfcn_downlink_mhz(1), 935.2)
        with self.assertRaises(ValueError):
            rf.arfcn_uplink_mhz(125)


class TestAntenna(unittest.TestCase):
    def test_horizontal_3db_point(self):
        self.assertAlmostEqual(float(rf.horizontal_gain_db(65 / 2, 0.0)), -3.0, places=1)

    def test_front_to_back_limit(self):
        self.assertEqual(float(rf.horizontal_gain_db(180, 0, 65, 25)), -25.0)

    def test_downtilt_increases_for_shorter_cell(self):
        self.assertGreater(rf.downtilt_deg(30, 1.5, 0.3, 8), rf.downtilt_deg(30, 1.5, 0.9, 8))


if __name__ == "__main__":
    unittest.main()
