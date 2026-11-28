import unittest
import numpy as np
from scipy.stats import multivariate_t
from src.bayesian_full import FullDP,FullMoments,predictive
from src.engrams import Engram
from src.utils import fingerprint

class BayesianFull(unittest.TestCase):
    def test_predictive(self):
        x=np.array([1.,2.]);s=FullMoments.empty(2)
        self.assertAlmostEqual(predictive(x,s),multivariate_t.logpdf(x,shape=np.eye(2),df=2))
        for row in [[1,2],[2,4],[3,1]]:s.add(np.array(row,float))
        np.testing.assert_allclose(s.scatter,np.cov([[1,2],[2,4],[3,1]],rowvar=False)*2)
    def test_modes(self):
        for m in [FullDP(allocation="sample"),Engram(mode="pitman_yor",allocation="sample"),Engram(mode="spherical_dp_means")]:
            xs=np.random.default_rng(2).normal(size=(20,3))
            for x in xs[:10]:m.observe(x)
            r=type(m).restore(m.snapshot())
            for x in xs[10:]:
                self.assertEqual(m.predict(x),r.predict(x))
                m.observe(x);r.observe(x)
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_py_zero_discount(self):
        a=Engram(mode="dp_gmm");b=Engram(mode="pitman_yor",discount=0)
        for x in [[1,2],[4,5],[1,2]]:
            self.assertEqual(a.predict(x),b.predict(x))
            a.observe(x);b.observe(x)
    def test_cap(self):
        m=FullDP(max_dimension=2)
        with self.assertRaises(ValueError):m.observe([1,2,3])
