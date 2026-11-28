import unittest
import itertools
import numpy as np
from src.blocked_temporal import ffbs,blocked_hmm
from src.clustering import offline
class BlockedTemporal(unittest.TestCase):
    def test_likelihood(self):
        L=np.log([[.7,.3],[.2,.8],[.6,.4]])
        T=np.array([[.8,.2],[.1,.9]]);p=np.array([.6,.4])
        expected=sum(p[a]*np.exp(L[0,a])*T[a,b]*np.exp(L[1,b])*T[b,c]*np.exp(L[2,c]) for a,b,c in itertools.product(range(2),repeat=3))
        _,ll=ffbs(L,T,p,np.random.default_rng(2))
        self.assertAlmostEqual(np.exp(ll),expected)
    def test_sampler(self):
        rng=np.random.default_rng(2);x=np.r_[rng.normal(0,.1,(10,2)),rng.normal(4,.1,(10,2))]
        for hierarchical in (False,True):
            a=blocked_hmm(x,capacity=3,sweeps=5,hierarchical=hierarchical)
            b=blocked_hmm(x,capacity=3,sweeps=5,hierarchical=hierarchical)
            np.testing.assert_equal(a["labels"],b["labels"])
            np.testing.assert_allclose(a["transition"].sum(1),1)
            self.assertTrue(np.isfinite(a["variances"]).all())
        self.assertEqual(offline("temporal_mixture",x,k=3,sweeps=3).shape,(20,))
