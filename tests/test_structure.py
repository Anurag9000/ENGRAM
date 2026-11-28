import unittest
import numpy as np
from src.view_engrams import ViewEngram
from src.utils import fingerprint

V=[{"id":"a","expression":{"source":"embedding"},"distance":"dist.l2sq"}]
def point(x): return (np.array([x],float),)

class Structure(unittest.TestCase):
    def test_split_full_history(self):
        m=ViewEngram(V,penalty=100,exemplars=8,split_every=6,split_min_support=2,split_gain=.5)
        for x in [0,.1,.2,5,5.1,5.2]: event=m.observe(point(x))
        self.assertIn("split",event)
        self.assertEqual(len(m.components),2)
        self.assertEqual(sum(c.n for c in m.components),6)
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(ViewEngram.restore(m.snapshot()).snapshot()))
    def test_reactivation(self):
        m=ViewEngram(V,penalty=.1,dormant_after=2,exemplars=2)
        m.observe(point(0));m.observe(point(3));m.observe(point(3))
        self.assertEqual(m.observe(point(0))["kind"],"reactivate")
    def test_reservoir_budget(self):
        m=ViewEngram(V,penalty=100,exemplars=3,memory_policy="reservoir",max_state_bytes=1024)
        for i in range(15):m.observe(point(i%3))
        self.assertEqual(len(m.components[0].examples),3)
        self.assertLessEqual(m.nbytes(),1024)
