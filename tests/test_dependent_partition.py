import unittest
import numpy as np
from src.dependent_partition import link_partition,ddcrp,dp_student_gibbs,weighted_marginal
from src.collapsed_partition import marginal,moments
from src.clustering import offline
class DependentPartition(unittest.TestCase):
    def test_links(self):
        np.testing.assert_equal(link_partition([0,0,2,2,1]),[0,0,1,1,0])
    def test_marginal(self):
        x=np.random.default_rng(2).normal(size=(8,3))
        self.assertAlmostEqual(weighted_marginal(x,np.ones(8)),marginal(moments(x,3)),places=10)
    def test_sampler(self):
        x=np.r_[np.zeros((5,2)),np.ones((5,2))*3]
        for fn in (ddcrp,dp_student_gibbs):
            a=fn(x,sweeps=3);b=fn(x,sweeps=3)
            np.testing.assert_equal(a["labels"],b["labels"])
            self.assertEqual(a["labels"].shape,(10,))
        a=ddcrp(x,sweeps=3,kernel="window",scale=1)
        self.assertTrue(np.all(np.arange(10)-a["links"]<=1))
        self.assertTrue(np.all(dp_student_gibbs(x,sweeps=3)["precisions"]>0))
        self.assertEqual(offline("dp_student_offline",x,sweeps=2).shape,(10,))
