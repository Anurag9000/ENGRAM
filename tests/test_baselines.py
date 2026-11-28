import unittest
import numpy as np
from src.baselines import spherical_kmeans,kmedoids,fuzzy_cmeans,kcenter,density_peaks,linkage_cluster,ksubspaces
from src.reproduction import FixedEngram

class Baselines(unittest.TestCase):
    def test_algorithms(self):
        x=np.r_[np.random.default_rng(0).normal([2,2],.1,size=(10,2)),
                np.random.default_rng(1).normal([-2,-2],.1,size=(10,2))]
        for fn in (spherical_kmeans,kmedoids,fuzzy_cmeans,kcenter,density_peaks,linkage_cluster):
            self.assertEqual(len(fn(x,2)),20)
        self.assertEqual(len(ksubspaces(x,2,rank=1)),20)
    def test_fixed(self):
        x=np.r_[np.zeros((5,2)),np.ones((5,2))]
        m=FixedEngram(k=2,exemplars=1,n_init=2,rate=0)
        m.initialize(x); initial=m.centers.copy()
        self.assertEqual(m.observe([0,0]),"reinforce")
        np.testing.assert_equal(m.centers,initial)
