import unittest
import numpy as np
from src.view_engrams import ViewEngram
from src.utils import fingerprint

V=[{"id":"a","expression":{"source":"embedding"},"distance":"dist.l2sq"},
   {"id":"b","expression":{"source":"embedding"},"distance":"dist.l2sq"}]
def point(a,b):return (np.array([a],float),np.array([b],float))

class AdaptiveFusion(unittest.TestCase):
    def test_weights_and_prefix(self):
        m=ViewEngram(V,penalty=.4,fusion_mode="adaptive_margin",fusion_rate=.5)
        m.observe(point(0,0));m.observe(point(3,0))
        before=fingerprint(m.snapshot())
        m.predict(point(0,.1))
        self.assertEqual(before,fingerprint(m.snapshot()))
        for _ in range(5):m.observe(point(0,.1))
        self.assertGreater(m.weights()[0],m.weights()[1])
        self.assertAlmostEqual(m.weights().sum(),1)
        r=ViewEngram.restore(m.snapshot())
        self.assertEqual(fingerprint(r.snapshot()),fingerprint(m.snapshot()))
    def test_fixed(self):
        m=ViewEngram(V,fusion_mode="fixed")
        self.assertAlmostEqual(m.distance(point(0,0),point(1,2)),2.5)
