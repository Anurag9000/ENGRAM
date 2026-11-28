import unittest
import numpy as np
from src.projected_graph_clustering import proclus,chameleon
from src.clustering import offline
class ProjectedGraphTests(unittest.TestCase):
    def test_proclus(self):
        x=np.random.default_rng(2).normal(size=(30,5));r=proclus(x,3,dimensions=3,return_subspaces=True)
        self.assertEqual(len(np.unique(r["labels"])),3)
        self.assertEqual(sum(map(len,r["subspaces"])),9)
        self.assertTrue(all(len(s)>=2 for s in r["subspaces"]))
        np.testing.assert_equal(r["labels"],offline("proclus",x,k=3,dimensions=3))
    def test_chameleon(self):
        rng=np.random.default_rng(2);x=np.r_[rng.normal(0,.05,(12,2)),rng.normal(4,.05,(12,2))]
        r=chameleon(x,k=2,neighbors=6,initial_parts=4,return_trace=True)
        self.assertEqual(len(r["merges"]),2)
        self.assertEqual(len(np.unique(r["labels"])),2)
        self.assertEqual(offline("chameleon",x,k=2,neighbors=6,initial_parts=4).shape,(24,))
