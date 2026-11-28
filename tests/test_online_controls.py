import unittest
import numpy as np
from src.online_controls import OnlineControl
from src.utils import fingerprint

class Controls(unittest.TestCase):
    def test_fixed(self):
        for mode in ("online_kmeans","online_gmm"):
            e=OnlineControl(mode=mode,k=2)
            for x in [[0,0],[1,1],[3,3],[-1,-1]]:e.observe(x)
            self.assertEqual(len(e.components),2)
            r=OnlineControl.restore(e.snapshot())
            self.assertEqual(fingerprint(e.snapshot()),fingerprint(r.snapshot()))
    def test_art(self):
        e=OnlineControl(mode="fuzzy_art",vigilance=.95)
        for x in [[0,0],[1,1],[0,0]]:e.observe(x)
        self.assertEqual(len(e.components),2)
        with self.assertRaises(ValueError):e.predict([2,0])
    def test_density(self):
        e=OnlineControl(mode="decayed_microclusters",epsilon=.1,min_support=2)
        e.observe([0,0]);out=e.observe([0,0])
        self.assertEqual(out["microcluster_role"],"outlier" if e.components[0].support<2 else "potential")
        e.observe([2,2]);self.assertEqual(len(e.components),2)
