import unittest
import numpy as np
from src import distribution_extensions as d

class DistributionExtensions(unittest.TestCase):
    def test_simple(self):
        self.assertAlmostEqual(d.alpha_beta([1,2],[1,2]),0)
        self.assertAlmostEqual(d.alpha_beta([1,2],[2,1]),1)
        self.assertAlmostEqual(d.anderson_darling([0,1],[0,1]),0)
        self.assertAlmostEqual(d.dudley([[0]],[[2]]),1,places=7)
        self.assertAlmostEqual(d.prokhorov([[0]],[[.2]]),.2,places=4)
        self.assertAlmostEqual(d.rank_biased_overlap([1,2,3],[1,2,3]),0)
        self.assertAlmostEqual(d.hazard_distance([1,2],[1,2],[0,1,2,3]),0)
    def test_ipm(self):
        a=np.array([[0.],[1.],[2.],[3.]])
        for fn in (d.fisher_ipm,d.sobolev_ipm,d.generalized_sliced_wasserstein):
            self.assertAlmostEqual(fn(a,a),0)
            self.assertGreater(fn(a,a+4),0)
        self.assertGreater(d.classifier_two_sample(a,a+20),0)
        p=d.density_ratio(a,a)
        self.assertTrue((p["weights"]>=0).all())
        self.assertTrue(np.isfinite(d.density_ratio_pearson(a,a)))
    def test_conditional(self):
        x=np.zeros((3,1));c=np.arange(3)[:,None]
        q=d.conditional_density(x,c,[[0]],[[1]])
        self.assertAlmostEqual(q[0],1/np.sqrt(2*np.pi))
