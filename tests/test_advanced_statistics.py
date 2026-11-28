import unittest
import numpy as np
from src import advanced_statistics as s,advanced_distances as d

class AdvancedNumerics(unittest.TestCase):
    def test_robust(self):
        self.assertEqual(s.hodges_lehmann([1,2,3]),2)
        self.assertAlmostEqual(s.huber([1,2,3]),2)
        np.testing.assert_allclose(s.l_moments([1,2,3],2),[2,2/3])
        np.testing.assert_allclose(s.cumulants([1,2,3],4),[2,2/3,0,-2/3],atol=1e-12)
        self.assertAlmostEqual(s.theil([1,1]),0)
        self.assertAlmostEqual(s.atkinson([1,1]),0)
    def test_information(self):
        rng=np.random.default_rng(1);a=rng.normal(size=(1000,1));b=a+.1*rng.normal(size=a.shape)
        self.assertGreater(s.continuous_mi(a,b),1)
        self.assertAlmostEqual(s.distance_correlation(a,a),1)
        self.assertGreater(s.cca(a,b)[0],.95)
        self.assertAlmostEqual(s.differential_entropy(a),.5*np.log(2*np.pi*np.e),delta=.2)
    def test_distances(self):
        a=[.2,.8];b=[.6,.4]
        for f in (d.chernoff,d.cressie_read,d.amari_alpha,d.psi,d.histogram_intersection):
            self.assertAlmostEqual(f(a,a),0,places=6)
            self.assertGreater(f(a,b),0)
        self.assertAlmostEqual(d.logdet(np.eye(2),np.eye(2)),0)
        self.assertAlmostEqual(d.von_neumann(np.eye(2),np.eye(2)),0)
        self.assertEqual(d.levenshtein([1,2,3],[1,3]),1)
        self.assertEqual(d.frechet([[0],[1]],[[1],[2]]),1)
        self.assertAlmostEqual(d.chordal([[1],[0]],[[0],[1]]),1)
