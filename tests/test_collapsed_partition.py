import unittest
import numpy as np
from src.collapsed_partition import marginal,moments,fit_partition,split_merge,partition_score
from src.mixtures import nig_predictive
from src.clustering import offline
class PartitionMCMC(unittest.TestCase):
    def test_marginal(self):
        x=np.random.default_rng(1).normal(size=(8,3))
        a=moments(x[:-1],3);b=moments(x,3)
        self.assertAlmostEqual(marginal(b)-marginal(a),nig_predictive(x[-1],a),places=10)
    def test_sampling(self):
        x=np.r_[np.zeros((5,2)),np.ones((5,2))*3]
        a=fit_partition(x,sweeps=4,split_merge_moves=3)
        b=fit_partition(x,sweeps=4,split_merge_moves=3)
        np.testing.assert_equal(a["labels"],b["labels"])
        self.assertEqual(a["split_merge_proposed"],12)
        self.assertTrue(np.isfinite(partition_score(x,a["labels"])))
        self.assertEqual(offline("dp_gibbs_offline",x,sweeps=2).shape,(10,))
    def test_move(self):
        x=np.zeros((4,1));rng=np.random.default_rng(5)
        z=np.zeros(4,int)
        for _ in range(20):
            z,_=split_merge(x,z,rng)
            self.assertEqual(len(z),4)
            self.assertEqual(set(z),set(range(len(set(z)))))
