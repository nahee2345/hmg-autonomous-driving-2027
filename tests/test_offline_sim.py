import unittest
from hmg_drive.offline_sim import CASES, evaluate, run, Scenario

class OfflineSimTests(unittest.TestCase):
    def test_scenarios(self):
        for case,expected in CASES:
            with self.subTest(case=case.name):
                r=run(case)
                self.assertFalse(r['collision'],r)
                self.assertFalse(r['red_violation'],r)
                self.assertFalse(r['destination_overshoot'],r)
                self.assertEqual(r['completed'],expected,r)
                self.assertLessEqual(r['final_speed_mps'],.2,r)
    def test_report(self):
        r=evaluate()
        self.assertEqual(r['passed'],r['scenario_count'],r)
    def test_repeatability(self): self.assertEqual(run(CASES[0][0]),run(CASES[0][0]))
    def test_dt(self):
        with self.assertRaises(ValueError): run(CASES[0][0],0.)
    def test_bad_input(self):
        with self.assertRaises(ValueError): run(Scenario('bad',duration_s=-1.))
    def test_collision_is_detected(self):
        self.assertTrue(run(Scenario('unavoidable',initial_speed=20.,obstacle_m=1.,duration_s=3.))['collision'])
