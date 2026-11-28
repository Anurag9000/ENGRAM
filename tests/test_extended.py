import unittest
import numpy as np
from src.extended_statistics import total_correlation,dual_total_correlation,o_information,expected_shortfall,gradient_conflict
from src.extended_distances import wasserstein_p,gaussian_kl,affine_invariant,renyi,tsallis
from src.hypothesis import holm,bh

class Extended(unittest.TestCase):
    def test_parity(self):
        x=np.array([[a,b,a^b] for a in (0,1) for b in (0,1)])
        self.assertAlmostEqual(total_correlation(x),np.log(2))
        self.assertAlmostEqual(dual_total_correlation(x),2*np.log(2))
        self.assertAlmostEqual(o_information(x),-np.log(2))
    def test_distances(self):
        self.assertAlmostEqual(wasserstein_p([0,2],[1,3]),1)
        self.assertAlmostEqual(gaussian_kl([0,0],np.eye(2),[0,0],np.eye(2)),0)
        self.assertAlmostEqual(affine_invariant(np.eye(2),np.eye(2)),0)
        self.assertAlmostEqual(renyi([.5,.5],[.5,.5]),0)
        self.assertAlmostEqual(tsallis([.5,.5],[.5,.5]),0)
    def test_tail(self):
        self.assertAlmostEqual(expected_shortfall([0,1,2,3],.375), (3+.5*2)/1.5)
        self.assertEqual(gradient_conflict([[1,0],[-1,0]]),1)
    def test_adjustment(self):
        np.testing.assert_allclose(holm([.01,.03,.04]),[.03,.06,.06])
        np.testing.assert_allclose(bh([.01,.03,.04]),[.03,.04,.04])
