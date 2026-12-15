import math
import unittest
from hmg_drive.routing import Edge
from hmg_drive.contracts import Command,RoadState,Signal
from hmg_drive.vehicle_2d import Pose,advance
from hmg_drive.path_following import RoutePath,RouteFollower
from hmg_drive.offline_2d import CASES,run,evaluate

class TestVehicle(unittest.TestCase):
    def test_straight(self):
        p=advance(Pose(0.,0.,0.,5.),Command(5.,0.,0.,'test'),.1)
        self.assertAlmostEqual(p.x_m,.5)
        self.assertAlmostEqual(p.y_m,0.)
    def test_turn_sign(self):
        for sign in (-1,1):
            p=advance(Pose(0.,0.,0.,5.),Command(5.,0.,sign*.2,'test'),.1)
            self.assertGreater(sign*p.yaw_rad,0.)
            self.assertGreater(sign*p.y_m,0.)
    def test_no_reverse_braking(self):
        p=advance(Pose(0.,0.,0.,.1),Command(0.,-6.,0.,'test'),.1)
        self.assertEqual(p.speed_mps,0.)
        self.assertAlmostEqual(p.x_m,.1**2/12.)
    def test_bad_command(self):
        with self.assertRaises(ValueError): advance(Pose(0.,0.,0.,1.),Command(1.,0.,1.,'test'),.1)
    def test_bad_dt(self):
        with self.assertRaises(ValueError): advance(Pose(0.,0.,0.,1.),Command(1.,0.,0.,'test'),.2)
    def test_bad_pose(self):
        with self.assertRaises(ValueError): Pose(math.nan,0.,0.,1.)

class TestRoute(unittest.TestCase):
    def setUp(self):
        self.edge=Edge('ab','a','b',((0.,0.),(100.,0.)),10.)
        self.path=RoutePath((self.edge,))
        self.f=RouteFollower(self.path)
    def test_signed_error(self):
        m=self.path.project(Pose(2.,.4,.1,3.),0.,5.)
        self.assertAlmostEqual(m.lateral_m,.4)
        self.assertAlmostEqual(m.heading_error_rad,.1)
        self.assertTrue(m.valid)
    def test_negative_error(self):
        self.assertLess(self.path.project(Pose(2.,-.4,0.,3.),0.,5.).lateral_m,0.)
    def test_far_off_route(self):
        cmd,m=self.f.step(Pose(0.,4.,0.,3.),.05)
        self.assertFalse(m.valid)
        self.assertEqual(cmd.reason,'route_match_invalid')
    def test_wrong_heading(self):
        self.assertFalse(self.path.project(Pose(0.,0.,math.pi,3.),0.,5.).valid)
    def test_no_jump(self):
        self.f.step(Pose(0.,0.,0.,4.),.05)
        cmd,m=self.f.step(Pose(70.,0.,0.,4.),.05)
        self.assertFalse(m.valid)
        self.assertEqual(self.f.progress_m,0.)
    def test_reset(self):
        self.f.step(Pose(2.,0.,0.,4.),.05)
        self.f.reset()
        self.assertEqual(self.f.progress_m,0.)
    def test_steering_correction(self):
        cmd,m=self.f.step(Pose(0.,.5,.05,4.),.05)
        self.assertLess(cmd.steering_rad,0.)
    def test_road_signal_preserved(self):
        cmd,m=self.f.step(Pose(0.,0.,0.,4.),.05,RoadState(4.,10.,signal=Signal.RED,stop_line_m=2.))
        self.assertEqual(cmd.target_speed_mps,0.)
    def test_invalid_road_preserved(self):
        cmd,m=self.f.step(Pose(0.,0.,0.,4.),.05,RoadState(4.,10.,route_valid=False))
        self.assertEqual(cmd.reason,'unavailable_input')
    def test_projection_window(self):
        m=self.path.project(Pose(40.,0.,0.,4.),0.,5.)
        self.assertFalse(m.valid)
        self.assertEqual(m.progress_m,5.)
    def test_all_scenarios(self):
        for c in CASES:
            with self.subTest(case=c.name):
                r=run(c)
                self.assertTrue(r['passed'],{k:v for k,v in r.items() if k!='trace'})
    def test_repeatability(self):
        self.assertEqual(run(CASES[0]),run(CASES[0]))
