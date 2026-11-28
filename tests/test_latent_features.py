import unittest
import numpy as np
from scipy.stats import multivariate_normal
from src.latent_features import log_likelihood,indian_buffet
class IBPTests(unittest.TestCase):
    def test_likelihood(self):
        x=np.array([[0.,1.],[1.,2.],[2.,1.]])
        z=np.array([[1,0],[1,1],[0,1]])
        expected=sum(multivariate_normal.logpdf(v,cov=.25*np.eye(3)+z@z.T) for v in x.T)
        self.assertAlmostEqual(log_likelihood(x,z),expected,places=10)
    def test_sampler(self):
        x=np.random.default_rng(2).normal(size=(12,3))
        a=indian_buffet(x,sweeps=4,max_features=8)
        b=indian_buffet(x,sweeps=4,max_features=8)
        z=a["features"]
        np.testing.assert_equal(z,b["features"])
        self.assertTrue(np.isin(z,[0,1]).all())
        self.assertEqual(z.shape[0],12)
        self.assertTrue((z.sum(0)>0).all())
        self.assertLessEqual(z.shape[1],8)
