import unittest
import numpy as np
from src.temporal_bayes import FranchiseHMM
from src.bayesian_views import BayesianViews
from src.utils import fingerprint

class TemporalBayes(unittest.TestCase):
    def test_franchise(self):
        m=FranchiseHMM(allocation="sample")
        for x in [[0,0],[0,.1],[3,3],[3,3],[0,0]]:m.observe(x)
        self.assertEqual(sum(m.transitions.values()),4)
        self.assertEqual(sum(c.stats.n for c in m.components),5)
        self.assertTrue(all(c.tables>=1 for c in m.components))
        before=fingerprint(m.snapshot())
        p=m.predict([0,0],False);self.assertAlmostEqual(sum(p["probabilities"].values()),1)
        self.assertEqual(before,fingerprint(m.snapshot()))
        r=FranchiseHMM.restore(m.snapshot())
        self.assertEqual(m.observe([2,2]),r.observe([2,2]))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_views(self):
        m=BayesianViews([{"id":"a"},{"id":"b"}])
        for x in [([0],[0,0]),([.1],[0,.1]),([5],[4,4])]:m.observe(x)
        self.assertEqual(sum(c.views[0].n for c in m.components),3)
        self.assertTrue(all(c.views[0].n==c.views[1].n for c in m.components))
        r=BayesianViews.restore(m.snapshot())
        self.assertEqual(fingerprint(r.snapshot()),fingerprint(m.snapshot()))
        self.assertAlmostEqual(sum(m.predict(([0],[0,0]),False)["probabilities"].values()),1)
    def test_budget(self):
        m=FranchiseHMM(max_state_bytes=256)
        with self.assertRaises(MemoryError):m.observe([0,0])
        self.assertEqual(m.time,0)
