import math
import unittest
from hmg_drive.sensors import SensorSpec,SensorKind,Packet,Synchronizer
from hmg_drive.localization import GnssFix,ImuReading,EgoSpeed,Localizer
from hmg_drive.route_pipeline import RoutePipeline
from hmg_drive.pipeline import Observation
from hmg_drive.path_following import RoutePath,RouteFollower
from hmg_drive.routing import Edge
from hmg_drive.contracts import RoadState,Signal

def setup_sync():
    return Synchronizer([SensorSpec('gnss',SensorKind.GNSS,'map',.2,False),
        SensorSpec('imu',SensorKind.IMU,'ego',.1),
        SensorSpec('ego',SensorKind.EGO,'ego',.1)])

def feed(s,k,t,x=None,y=0.,heading=0.,rate=0.,speed=4.,sigma=.1):
    s.ingest(Packet('imu','ego',k,t,ImuReading(rate,heading)))
    s.ingest(Packet('ego','ego',k,t,EgoSpeed(speed)))
    if x is not None: s.ingest(Packet('gnss','map',k,t,GnssFix(x,y,sigma)))
    return s.snapshot(k,t)

class LocalizationTests(unittest.TestCase):
    def setUp(self):
        self.s=setup_sync()
        self.l=Localizer()
    def test_initial_fix_required(self):
        self.assertFalse(self.l.update(feed(self.s,0,0.)).valid)
    def test_initial_position(self):
        e=self.l.update(feed(self.s,0,0.,10.,2.))
        self.assertTrue(e.valid)
        self.assertEqual(e.pose.x_m,10.)
    def test_dead_reckon(self):
        self.l.update(feed(self.s,0,0.,0.))
        e=self.l.update(feed(self.s,1,.05))
        self.assertAlmostEqual(e.pose.x_m,.2)
        self.assertEqual(e.reason,'dead_reckoning')
    def test_reused_fix_not_fused(self):
        self.l.update(feed(self.s,0,0.,0.))
        e=self.l.update(feed(self.s,1,.05))
        self.assertEqual(e.gnss_age_s,.05)
    def test_gnss_correction(self):
        self.l.update(feed(self.s,0,0.,0.))
        e=self.l.update(feed(self.s,1,.05,.3))
        self.assertAlmostEqual(e.pose.x_m,.235)
    def test_jump_rejection(self):
        self.l.update(feed(self.s,0,0.,0.))
        e=self.l.update(feed(self.s,1,.05,100.))
        self.assertEqual(e.reason,'gnss_rejected')
        self.assertAlmostEqual(e.pose.x_m,.2)
    def test_bad_quality(self):
        self.l.update(feed(self.s,0,0.,0.))
        e=self.l.update(feed(self.s,1,.05,.2,sigma=2.))
        self.assertEqual(e.reason,'dead_reckoning')
    def test_timeout(self):
        self.l.update(feed(self.s,0,0.,0.))
        for k in range(1,23): e=self.l.update(feed(self.s,k,k*.05))
        self.assertFalse(e.valid)
        self.assertEqual(e.reason,'gnss_timeout')
    def test_gnss_recovery(self):
        self.test_timeout()
        e=self.l.update(feed(self.s,23,1.15,4.6))
        self.assertTrue(e.valid)
    def test_gap_latches(self):
        self.l.update(feed(self.s,0,0.,0.))
        self.assertEqual(self.l.update(feed(self.s,8,.4,1.6)).reason,'clock_gap')
        self.assertEqual(self.l.update(feed(self.s,9,.45,1.8)).reason,'relocalization_required')
    def test_reset(self):
        self.test_gap_latches()
        self.l.reset()
        self.assertTrue(self.l.update(feed(self.s,10,.5,2.)).valid)
    def test_heading_wrap(self):
        self.l.update(feed(self.s,0,0.,0.,heading=math.pi-.01))
        e=self.l.update(feed(self.s,1,.05,heading=-math.pi+.01,rate=.4))
        self.assertTrue(e.valid)
        self.assertAlmostEqual(e.pose.yaw_rad,-math.pi+.01)
    def test_heading_fault(self):
        self.l.update(feed(self.s,0,0.,0.))
        self.assertFalse(self.l.update(feed(self.s,1,.05,heading=2.)).valid)
    def test_replay(self):
        s=feed(self.s,0,0.,0.)
        self.l.update(s)
        self.assertEqual(self.l.update(s).reason,'replay')
    def test_old_motion_rejected(self):
        self.l.update(feed(self.s,0,0.,0.))
        self.assertFalse(self.l.update(self.s.snapshot(1,.05)).valid)
    def test_bad_inputs(self):
        with self.assertRaises(ValueError): GnssFix(0.,0.,math.nan)
        with self.assertRaises(ValueError): EgoSpeed(-1.)

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.s=setup_sync()
        self.path=RoutePath((Edge('a','start','goal',((0.,0.),(100.,0.)),10.),))
        self.p=RoutePipeline(RouteFollower(self.path),lambda s:Observation(s.tick,s.stamp_s,RoadState(4.,10.)))
    def frame(self,k,x=None):
        return self.p.step(feed(self.s,k,k*.05,x))
    def test_recovery_gate(self):
        self.assertEqual(self.frame(0,0.).command.reason,'recovery_hold')
        self.assertFalse(self.frame(1).ready)
        self.assertTrue(self.frame(2).ready)
    def test_sensor_loss(self):
        self.test_recovery_gate()
        d=self.p.step(self.s.snapshot(3,.15))
        self.assertFalse(d.ready)
        self.assertLess(d.command.acceleration_mps2,0.)
    def test_recovery_after_loss(self):
        self.test_sensor_loss()
        self.assertFalse(self.frame(4,.8).ready)
        self.assertFalse(self.frame(5).ready)
        self.assertTrue(self.frame(6).ready)
    def test_expired(self):
        d=self.frame(0,0.)
        self.assertEqual(self.p.command_at(d,.1).reason,'command_expired')
    def test_superseded(self):
        d=self.frame(0,0.)
        self.frame(1)
        self.assertEqual(self.p.command_at(d,.01).reason,'command_expired')
    def test_red_signal(self):
        self.p.perceive=lambda s:Observation(s.tick,s.stamp_s,RoadState(4.,10.,signal=Signal.RED,stop_line_m=2.))
        self.frame(0,0.)
        self.frame(1)
        self.assertEqual(self.frame(2).command.target_speed_mps,0.)
    def test_mismatched_speed(self):
        self.p.perceive=lambda s:Observation(s.tick,s.stamp_s,RoadState(20.,10.))
        self.assertEqual(self.frame(0,0.).command.reason,'speed_mismatch')
    def test_off_route(self):
        d=self.p.step(feed(self.s,0,0.,0.,y=5.))
        self.assertFalse(d.ready)
        self.assertEqual(d.command.reason,'route_or_road_unavailable')
