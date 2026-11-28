import unittest
import numpy as np
from src.view_engrams import ViewEngram
from src.utils import fingerprint
V=[{"id":"a","expression":{"source":"embedding"},"distance":"dist.l2sq"},{"id":"b","expression":{"source":"embedding"},"distance":"dist.l2sq"}]
def p(a,b):return (np.array([a],float),np.array([b],float))

class LocalSpecialization(unittest.TestCase):
    def test_local(self):
        m=ViewEngram(V,penalty=.4,fusion_mode="local_margin",fusion_rate=.5,adaptive_bank=True,exemplars=6)
        m.observe(p(0,0));m.observe(p(3,0))
        for _ in range(5):m.observe(p(0,.1))
        a,b=m.components
        self.assertGreater(m.weights(a)[0],m.weights(a)[1])
        np.testing.assert_allclose(m.weights(b),[.5,.5])
        r=ViewEngram.restore(m.snapshot())
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_gate(self):
        m=ViewEngram(V,penalty=.1,birth_cusum=10)
        self.assertEqual(m.observe(p(0,0))["kind"],"birth")
        self.assertEqual(m.observe(p(1,1))["kind"],"candidate")
        for _ in range(9):out=m.observe(p(1,1))
        self.assertEqual(len(m.components),2)
    def test_archive(self):
        m=ViewEngram(V,penalty=.2,archive_after=2,exemplars=4)
        for _ in range(3):m.observe(p(0,0))
        m.observe(p(3,3));m.observe(p(3,3))
        self.assertEqual(len(m.components[0].examples),1)
        self.assertEqual(m.observe(p(0,0))["kind"],"reinforce" if m.params["dormant_after"]>m.time else "reactivate")
