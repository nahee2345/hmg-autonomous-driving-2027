import unittest
from hmg_drive.sensors import SensorKind,SensorSpec,Packet,Synchronizer
from hmg_drive.pipeline import ExpertPipeline,Observation
from hmg_drive.contracts import RoadState

def sync():
    return Synchronizer([SensorSpec('cam',SensorKind.RGB,'cam',.2),
        SensorSpec('imu',SensorKind.IMU,'imu',.1),
        SensorSpec('radar',SensorKind.RADAR,'radar',.2,False)],max_skew_s=.05)

def packet(name,tick,stamp):
    return Packet(name,name,tick,stamp,b'test')

class SensorsTest(unittest.TestCase):
    def setUp(self): self.s=sync()
    def feed(self,tick,stamp):
        for n in ('cam','imu'): self.s.ingest(packet(n,tick,stamp))
    def test_ready(self):
        self.feed(1,.1)
        self.assertTrue(self.s.snapshot(1,.1).healthy)
    def test_missing(self):
        self.s.ingest(packet('cam',1,.1))
        self.assertIn('imu:missing_or_stale',self.s.snapshot(1,.1).faults)
    def test_stale(self):
        self.feed(1,.1)
        self.assertFalse(self.s.snapshot(5,.5).healthy)
    def test_future(self):
        self.feed(2,.2)
        self.assertFalse(self.s.snapshot(1,.1).healthy)
    def test_future_tick(self):
        self.s.ingest(packet('cam',2,.1))
        self.s.ingest(packet('imu',1,.1))
        self.assertFalse(self.s.snapshot(1,.1).healthy)
    def test_skew(self):
        self.s.ingest(packet('cam',1,.10))
        self.s.ingest(packet('imu',2,.18))
        self.assertIn('required_sensor_skew',self.s.snapshot(2,.18).faults)
    def test_duplicate(self):
        self.feed(1,.1)
        with self.assertRaises(ValueError): self.s.ingest(packet('cam',1,.1))
    def test_wrong_frame(self):
        with self.assertRaises(ValueError): self.s.ingest(Packet('cam','bad',1,.1,b'x'))
    def test_unknown(self):
        with self.assertRaises(ValueError): self.s.ingest(packet('unknown',1,.1))
    def test_reverse_timestamp(self):
        self.feed(1,.1)
        with self.assertRaises(ValueError): self.s.ingest(packet('cam',2,.09))
    def test_optional_stale(self):
        self.s.ingest(packet('radar',1,.1))
        self.feed(5,.5)
        s=self.s.snapshot(5,.5)
        self.assertTrue(s.healthy)
        self.assertEqual(len(s.packets),2)
    def test_replay_clock(self):
        self.s.snapshot(1,.1)
        with self.assertRaises(ValueError): self.s.snapshot(1,.1)
    def test_reset(self):
        self.feed(5,.5)
        self.s.snapshot(5,.5)
        self.s.reset()
        self.assertFalse(self.s.snapshot(0,0.).healthy)
    def test_bounded(self):
        for t in range(50): self.feed(t,t*.1)
        self.assertEqual(len(self.s.buffers['cam']),32)
    def test_pipeline(self):
        p=ExpertPipeline(lambda s:Observation(s.tick,s.stamp_s,RoadState(3.,10.)))
        self.feed(1,.1)
        self.assertGreater(p.step(self.s.snapshot(1,.1)).acceleration_mps2,0.)
        self.assertEqual(p.step(self.s.snapshot(5,.5)).reason,'sensor_unavailable')
        self.feed(6,.6)
        self.assertGreater(p.step(self.s.snapshot(6,.6)).acceleration_mps2,0.)
    def test_pipeline_bad_observation(self):
        p=ExpertPipeline(lambda s:Observation(s.tick-1,s.stamp_s,RoadState(3.,10.)))
        self.feed(1,.1)
        self.assertEqual(p.step(self.s.snapshot(1,.1)).reason,'observation_mismatch')
    def test_pipeline_replay(self):
        p=ExpertPipeline(lambda s:Observation(s.tick,s.stamp_s,RoadState(3.,10.)))
        self.feed(1,.1)
        snap=self.s.snapshot(1,.1)
        p.step(snap)
        self.assertEqual(p.step(snap).reason,'replayed_snapshot')
    def test_pipeline_exception(self):
        def bad(s): raise RuntimeError('decoder')
        p=ExpertPipeline(bad)
        self.feed(1,.1)
        self.assertEqual(p.step(self.s.snapshot(1,.1)).reason,'pipeline_error')
    def test_pipeline_invalid_road(self):
        p=ExpertPipeline(lambda s:Observation(s.tick,s.stamp_s,RoadState(-1.,10.)))
        self.feed(1,.1)
        self.assertEqual(p.step(self.s.snapshot(1,.1)).reason,'pipeline_error')
