import math
import unittest
from hmg_drive.routing import Edge, LaneGraph, NoRoute, preview

class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.ab=Edge('ab','a','b',((0.,0.),(10.,0.)),5.)
        self.bc=Edge('bc','b','c',((10.,0.),(20.,0.)),5.)
        self.ac=Edge('ac','a','c',((0.,0.),(10.,10.),(20.,0.)),20.)
        self.g=LaneGraph([self.ab,self.bc,self.ac])
    def test_fastest(self): self.assertEqual(self.g.route('a','c'),(self.ac,))
    def test_ordered_waypoint(self): self.assertEqual(self.g.route('a','c',via=('b',)),(self.ab,self.bc))
    def test_blocked(self): self.assertEqual(self.g.route('a','c',blocked=('ac',)),(self.ab,self.bc))
    def test_directed(self):
        with self.assertRaises(NoRoute): self.g.route('c','a')
    def test_disconnected(self):
        with self.assertRaises(NoRoute): self.g.route('a','c',blocked=('ab','ac'))
    def test_unknown(self):
        with self.assertRaises(NoRoute): self.g.route('a','z')
    def test_same_node(self): self.assertEqual(self.g.route('a','a'),())
    def test_duplicate(self):
        with self.assertRaises(ValueError): LaneGraph([self.ab,self.ab])
    def test_invalid_geometry(self):
        with self.assertRaises(ValueError): Edge('d','x','y',((0.,0.),(0.,0.)),5.)
    def test_invalid_speed(self):
        with self.assertRaises(ValueError): Edge('d','x','y',((0.,0.),(1.,0.)),math.nan)
    def test_sample(self): self.assertEqual(self.ab.sample(5.),(5.,0.,0.))
    def test_preview(self): self.assertEqual(preview((self.ab,self.bc),8.,(0.,5.,50.)),((8.,0.,0.),(13.,0.,0.),(20.,0.,0.)))
    def test_bad_preview(self):
        with self.assertRaises(ValueError): preview((self.bc,self.ab),0.,(1.,))
    def test_bad_block(self):
        with self.assertRaises(ValueError): self.g.route('a','c',blocked=('z',))

    def test_repeated_edge_preview(self):
        ba=Edge('ba','b','a',((10.,0.),(0.,0.)),5.)
        x,y,heading=preview((self.ab,ba,self.ab),15.,(0.,))[0]
        self.assertAlmostEqual(x,5.)
        self.assertAlmostEqual(y,0.)
        self.assertAlmostEqual(abs(heading),math.pi)
