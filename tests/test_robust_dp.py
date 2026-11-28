import unittest
import numpy as np
from scipy.integrate import quad
from scipy.stats import gamma,norm
from src.robust_dp import RobustDP
from src.utils import fingerprint

class RobustDPTests(unittest.TestCase):
    def test_predictive(self):
        m=RobustDP(df=6,scale=.5,quadrature=96)
        x=np.array([.4]);c=m._prior(1)
        expected=quad(lambda t:gamma.pdf(t,3,scale=1/3)*norm.pdf(x[0],scale=np.sqrt(1+.25/t)),0,np.inf)[0]
        self.assertAlmostEqual(np.exp(m._terms(x,c)[0]),expected,places=5)
    def test_resume(self):
        m=RobustDP(allocation="sample")
        for x in [[0,0],[.1,0],[4,4],[.1,.1]]:m.observe(x)
        self.assertEqual(sum(c.n for c in m.components),4)
        before=fingerprint(m.snapshot())
        self.assertAlmostEqual(sum(m.predict([0,0],False)["probabilities"].values()),1)
        self.assertEqual(before,fingerprint(m.snapshot()))
        r=RobustDP.restore(m.snapshot())
        self.assertEqual(m.observe([2,2]),r.observe([2,2]))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_robust_precision(self):
        m=RobustDP(scale=.2)
        for _ in range(20):m.observe([0.],{"new":not m.components,"id":0})
        near=m._terms(np.array([0.]),m.components[0]);far=m._terms(np.array([3.]),m.components[0])
        self.assertGreater(near[1]@m.precision,far[1]@m.precision)
    def test_budget(self):
        m=RobustDP(max_state_bytes=700)
        self.assertEqual(m.observe([0.,0.])["kind"],"capacity_reject")
