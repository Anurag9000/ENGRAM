import unittest
import numpy as np
from scipy.stats import multivariate_t
from src.factor_partition import posterior,log_marginal,factor_gibbs
from src.clustering import offline
class FactorPartition(unittest.TestCase):
    def test_predictive(self):
        rng=np.random.default_rng(1);x=rng.normal(size=(5,3));h=rng.normal(size=(5,2))
        A,B,a,b,_=posterior(x[:-1],h[:-1]);v=np.r_[1.,h[-1]]
        scale=b/a*(1+v@np.linalg.solve(A,v))
        from scipy.stats import t
        ll=t.logpdf(x[-1],df=2*a,loc=v@B,scale=np.sqrt(scale)).sum()
        self.assertAlmostEqual(log_marginal(x,h)-log_marginal(x[:-1],h[:-1]),ll,places=9)
    def test_sampler(self):
        x=np.random.default_rng(2).normal(size=(12,4))
        a=factor_gibbs(x,rank=2,sweeps=3);b=factor_gibbs(x,rank=2,sweeps=3)
        np.testing.assert_equal(a["labels"],b["labels"])
        np.testing.assert_allclose(a["latent_factors"],b["latent_factors"])
        self.assertEqual(a["latent_factors"].shape,(12,2))
        self.assertEqual(offline("dp_factor_model",x,rank=2,sweeps=2).shape,(12,))
