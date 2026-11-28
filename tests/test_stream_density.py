import unittest
import numpy as np
from src.stream_density import DensityStream
from src.utils import fingerprint

class StreamDensity(unittest.TestCase):
    def test_promotion(self):
        m=DensityStream(epsilon=.1,mu=4,beta=.5,decay=.001)
        for _ in range(4):m.observe([0,0])
        self.assertTrue(m.components[0].potential)
        self.assertEqual(len(m.components),1)
        m.observe([3,3]);self.assertEqual(len(m.components),2)
        r=DensityStream.restore(m.snapshot())
        self.assertEqual(fingerprint(r.snapshot()),fingerprint(m.snapshot()))
    def test_budget_microclusters(self):
        m=DensityStream(mode="clustream_micro",max_microclusters=2,initial_radius=.1)
        for x in [[0,0],[3,3],[9,9]]:m.observe(x)
        self.assertEqual(len(m.components),2)
        self.assertEqual(sum(c.mass for c in m.components),3)
    def test_pruning(self):
        m=DensityStream(epsilon=.05,mu=4,beta=.5,decay=.5)
        m.observe([10,10])
        for _ in range(8):m.observe([0,0])
        self.assertFalse(any(np.linalg.norm(c.mean-[10,10])<1 for c in m.components))
