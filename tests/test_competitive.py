import unittest
import numpy as np
from src.competitive import Competitive
from src.extra_baselines import kernel_kmeans,normalized_cuts,markov_clustering
from src.utils import fingerprint

class CompetitiveTests(unittest.TestCase):
    def test_modes(self):
        for mode in Competitive.MODES:
            m=Competitive(mode,k=2,insert_every=4,max_components=8)
            for x in [[1,0],[0,1],[1,.1],[.1,1]]*4:m.observe(x)
            r=Competitive.restore(m.snapshot())
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
            self.assertEqual(m.predict([1,0]),r.predict([1,0]))
            self.assertLessEqual(len(m.components),8)
    def test_baselines(self):
        x=np.r_[np.random.default_rng(42).normal(0,.1,(10,2)),np.random.default_rng(43).normal(3,.1,(10,2))]
        for f in (kernel_kmeans,normalized_cuts):
            self.assertEqual(len(np.unique(f(x,2))),2)
        self.assertEqual(len(markov_clustering(x,neighbors=3)),20)
