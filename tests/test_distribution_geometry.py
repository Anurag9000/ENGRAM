import unittest,importlib.util
import numpy as np
from src import distribution_geometry as d,quantile_extensions as q
class DistributionGeometry(unittest.TestCase):
    def test_barycenter(self):
        np.testing.assert_allclose(d.wasserstein_barycenter_1d([[0],[4]],weights=[1,3]),3)
    def test_shapes(self):
        x=np.arange(8.)[:,None]
        for fn,kw in ((d.geodesic_distance,{"neighbors":2}),(d.diffusion_distance,{})):
            self.assertAlmostEqual(fn(x,x+2,**kw),0,places=8)
        self.assertAlmostEqual(d.local_mmd(x,x,anchors=[[0],[7]]),0,places=8)
        self.assertGreater(d.local_mmd(x,x+20,anchors=[[0],[7]]),0)
    def test_conditional(self):
        x=np.arange(12.)
        r=d.conditional_independence(x,x,np.repeat([0,1],6),repeats=19)
        self.assertGreaterEqual(r["pvalue"],.05)
        self.assertEqual(r["strata"],2)
    def test_fusion(self):
        self.assertAlmostEqual(d.copula_fusion([.2,.8],np.eye(2)),0)
        self.assertAlmostEqual(d.bayesian_averaging(np.log([.2,.6]),np.log([.5,.5])),np.log(.4))
        x=np.random.default_rng(5).normal(size=(30,3))
        self.assertGreater(np.linalg.eigvalsh(d.gaussian_copula_correlation(x)).min(),0)
    def test_recursive(self):
        np.testing.assert_allclose(q.recursive_divergence(np.repeat([0.,1.,3.],4),window=4),[1.,2.])
    @unittest.skipUnless(importlib.util.find_spec("datasketches"),"Optional DataSketches")
    def test_sketches(self):
        x=np.arange(1000.)
        for f in (q.kll_quantiles,q.tdigest_quantiles):
            z=f(x,q=[0,.5,1]);self.assertLess(abs(z[1]-499.5),40)
            self.assertTrue(np.all(np.diff(z)>=0))
