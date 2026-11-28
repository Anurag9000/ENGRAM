import unittest
import numpy as np
from src.temporal_models import *
from src.sequential import path_scores
class TemporalModels(unittest.TestCase):
    def test_ks(self):
        x=np.r_[np.zeros(20),np.ones(8)]
        p=path_scores({"id":"kswin_score","window":16,"recent":8},x)
        self.assertIsNone(p[0]);self.assertEqual(p[-1],1)
    def test_cusum(self):
        d=CrosierCUSUM(allowance=.5)
        self.assertEqual(d.update(2),1.5)
        self.assertEqual(d.update(0),1.)
    def test_e_cs(self):
        e=BoundedMeanE();cs=BoundedMeanCS()
        for _ in range(100):v=e.update(1);q=cs.update(1)
        self.assertGreater(v,e.threshold(.05))
        self.assertGreater(q,1)
        self.assertGreater(cs.interval[0],.5)
    def test_state(self):
        k=LinearGaussianInnovation(F=[[1]],H=[[1]],Q=[[0]],R=[[1]],mean=[0],covariance=[[1]])
        self.assertAlmostEqual(k.update(2),2)
        np.testing.assert_allclose(k.m,[1])
        np.testing.assert_allclose(k.P,[[.5]])
        h=GaussianHMMEvidence()
        self.assertTrue(np.isfinite(h.update(0)))
        self.assertAlmostEqual(np.exp(h.logp).sum(),1)
