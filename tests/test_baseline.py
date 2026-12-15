import math
import unittest
from dataclasses import replace
from hmg_drive.contracts import RoadState, Signal
from hmg_drive.baseline import Baseline, Config

class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.p = Baseline()
        self.s = RoadState(10., 15.)
    def test_clear(self): self.assertEqual(self.p.step(self.s).target_speed_mps,15.)
    def test_speed_limit(self): self.assertLess(self.p.step(replace(self.s,speed_limit_mps=5.)).acceleration_mps2,0.)
    def test_curve(self): self.assertLess(self.p.step(replace(self.s,curvature_inv_m=.2)).target_speed_mps,4.)
    def test_red(self): self.assertEqual(self.p.step(replace(self.s,signal=Signal.RED,stop_line_m=3.)).target_speed_mps,0.)
    def test_yellow(self): self.assertLess(self.p.step(replace(self.s,signal=Signal.YELLOW,stop_line_m=20.)).target_speed_mps,10.)
    def test_green(self): self.assertEqual(self.p.step(replace(self.s,signal=Signal.GREEN,stop_line_m=2.)).target_speed_mps,15.)
    def test_unknown(self): self.assertEqual(self.p.step(replace(self.s,signal=Signal.UNKNOWN)).target_speed_mps,0.)
    def test_pedestrian_conflict(self): self.assertEqual(self.p.step(replace(self.s,crossing_conflict_m=5.)).reason,'emergency_brake')
    def test_lead_follow(self): self.assertLess(self.p.step(replace(self.s,lead_gap_m=15.,lead_speed_mps=8.)).target_speed_mps,8.)
    def test_lead_emergency(self): self.assertEqual(self.p.step(replace(self.s,lead_gap_m=5.,lead_speed_mps=0.)).reason,'emergency_brake')
    def test_destination(self): self.assertEqual(self.p.step(replace(self.s,destination_m=2.)).target_speed_mps,0.)
    def test_stale(self): self.assertEqual(self.p.step(replace(self.s,perception_age_s=.3)).reason,'unavailable_input')
    def test_invalid_route(self): self.assertEqual(self.p.step(replace(self.s,route_valid=False)).target_speed_mps,0.)
    def test_invalid_nan(self): self.assertEqual(self.p.step(replace(self.s,speed_mps=math.nan)).reason,'invalid_input')
    def test_negative_gap(self): self.assertEqual(self.p.step(replace(self.s,lead_gap_m=-1.,lead_speed_mps=0.)).reason,'invalid_input')
    def test_partial_lead(self): self.assertEqual(self.p.step(replace(self.s,lead_gap_m=1.)).reason,'invalid_input')
    def test_steer_limit(self): self.assertLessEqual(abs(self.p.step(replace(self.s,lane_error_m=100.)).steering_rad),.5)
    def test_steer_sign(self): self.assertLess(self.p.step(replace(self.s,lane_error_m=1.)).steering_rad,0.)
    def test_brake_limit(self): self.assertGreaterEqual(self.p.step(replace(self.s,lead_gap_m=1.,lead_speed_mps=0.)).acceleration_mps2,-6.)
    def test_config(self):
        with self.assertRaises(ValueError): Config(wheelbase_m=0.)
    def test_conflict_over_green(self): self.assertEqual(self.p.step(replace(self.s,signal=Signal.GREEN,crossing_conflict_m=4.)).reason,'emergency_brake')
    def test_highway_clear(self): self.assertEqual(self.p.step(RoadState(25.,30.)).target_speed_mps,30.)

    def test_missing_speed(self): self.assertEqual(self.p.step(replace(self.s,speed_mps=None)).reason,'invalid_input')
    def test_missing_limit(self): self.assertEqual(self.p.step(replace(self.s,speed_limit_mps=None)).reason,'invalid_input')
    def test_missing_age(self): self.assertEqual(self.p.step(replace(self.s,perception_age_s=None)).reason,'invalid_input')
    def test_invalid_route_type(self): self.assertEqual(self.p.step(replace(self.s,route_valid='false')).reason,'invalid_input')

if __name__ == '__main__': unittest.main()
