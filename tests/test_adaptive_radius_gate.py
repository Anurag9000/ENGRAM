import unittest
import numpy as np
from src.view_engrams import ViewEngram,Representative
from src.utils import fingerprint

def point(x):return (np.array([x],float),)
V=[{"id":"a","distance":"dist.l2","expression":{"source":"embedding"}}]

class AdaptiveRadiusGate(unittest.TestCase):
    def test_compatible_not_nearest(self):
        for mode in ("fixed","maximum","median","rank","consensus","adaptive_margin","local_margin"):
            m=ViewEngram(V,penalty=1.,radius_quantile=.5,radius_multiplier=1.,radius_min_support=1,fusion_mode=mode)
            m.components=[Representative(0,[point(0)],n=1,residuals=[.1]),
                          Representative(1,[point(2)],n=1,residuals=[2.])]
            m.next_id=2
            before=fingerprint(m.snapshot())
            self.assertEqual(m.predict(point(.4))["id"],1)
            self.assertFalse(m.predict(point(.4))["new"])
            self.assertEqual(m.predict(point(.4),allow_new=False)["id"],0)
            self.assertTrue(m.predict(point(5))["new"])
            self.assertEqual(before,fingerprint(m.snapshot()))
    def test_infinite_distance_abstention(self):
        # Two disjoint probability supports have infinite directed KL.
        v=[{"id":"p","distance":"dist.kl","expression":{"op":"histogram","input":{"source":"embedding"},"params":{"edges":[0,1,2]}}}]
        m=ViewEngram(v,penalty=1.)
        m.observe((np.array([1.,0.]),))
        a=m.predict((np.array([0.,1.]),),allow_new=False)
        self.assertIsNone(a["id"])
        self.assertIsNone(a["score"])
