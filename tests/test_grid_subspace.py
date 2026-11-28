import unittest
import numpy as np
from src.grid_subspace import clique,robust_lrr,hypergraph_clustering
class GridSubspace(unittest.TestCase):
    def test_clique(self):
        x=np.r_[np.zeros((5,2)),np.ones((5,2))]
        a=clique(x,bins=4,density=.2,max_order=2)
        r=next(v for v in a if v["features"]==[0,1])
        self.assertEqual(r["clusters"],[list(range(5)),list(range(5,10))])
    def test_hypergraph(self):
        x=np.r_[np.tile([1.,0.],(5,1)),np.tile([0.,1.],(5,1))]
        y=hypergraph_clustering(x,k=2)
        self.assertEqual(len(set(y[:5])),1);self.assertNotEqual(y[0],y[-1])
    def test_lrr(self):
        x=np.r_[np.tile([1.,0.],(4,1)),np.tile([0.,1.],(4,1))]
        r=robust_lrr(x,k=2,regularization=1.,iterations=100,return_diagnostics=True)
        self.assertTrue(r["feasible"]);self.assertLess(r["primal_residual"][-1],1e-5)
        self.assertNotEqual(r["labels"][0],r["labels"][-1])
