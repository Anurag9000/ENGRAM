import unittest
import numpy as np
from src.advanced_cluster_controls import *
from src.clustering import offline
class AdvancedClusterControls(unittest.TestCase):
    def test_hierarchy(self):
        x=np.r_[np.zeros((4,2)),np.ones((4,2))*10]
        r=bayesian_hierarchy(x,return_tree=True)
        self.assertEqual(len(r["tree"]),15)
        self.assertTrue(np.all(r["labels"]>=0))
        self.assertNotEqual(r["labels"][0],r["labels"][-1])
        for q in r["tree"]:self.assertTrue(0<=q["prob"]<=1)
    def test_projected(self):
        x=np.random.default_rng(1).normal(size=(20,4))
        r=projected_medoids(x,3,dimensions=2,return_subspaces=True)
        self.assertEqual(len(np.unique(r["labels"])),3)
        self.assertTrue(all(len(s)==2 for s in r["subspaces"]))
    def test_distributions(self):
        x=np.array([[0,1,2],[2,1,0],[10,11,12],[12,11,10]])
        y=offline("distribution_barycenters",x,k=2)
        self.assertEqual(y[0],y[1]);self.assertEqual(y[2],y[3]);self.assertNotEqual(y[0],y[2])
