import unittest
import numpy as np
from src.clustering import offline

class HierarchyTests(unittest.TestCase):
    def test_separated(self):
        rng=np.random.default_rng(42)
        x=np.r_[rng.normal(0,.05,(15,2)),rng.normal(4,.05,(15,2))]
        for name,params in (("cure",{"k":2}),("rock",{"k":2,"radius":.5}),
                            ("shared_neighbor",{"neighbors":8,"shared_min":2,"min_samples":2}),
                            ("possibilistic_cmeans",{"k":2,"eta":.1})):
            y=offline(name,x,**params)
            self.assertEqual(y.shape,(30,))
            self.assertNotEqual(y[0],y[-1])
            if name!="shared_neighbor":self.assertEqual(len(np.unique(y)),2)
    def test_caps(self):
        with self.assertRaises(ValueError):offline("cure",np.zeros((8,2)),k=2,max_samples=4)
        with self.assertRaises(ValueError):offline("shared_neighbor",np.zeros((4,2)),neighbors=4)
