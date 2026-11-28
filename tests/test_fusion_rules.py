import unittest
import numpy as np
from src.fusion_rules import aggregate,rank_aggregation,consensus
from src.view_engrams import ViewEngram
from src.utils import fingerprint
V=[{"id":"a","distance":"dist.l2sq","expression":{"source":"embedding"}},
   {"id":"b","distance":"dist.l2sq","expression":{"source":"embedding"}}]
def p(a,b):return (np.array([a],float),np.array([b],float))
class FusionRules(unittest.TestCase):
    def test_math(self):
        self.assertEqual(aggregate([1,9],[.7,.3],"median"),1)
        self.assertEqual(aggregate([1,9],[.7,.3],"maximum"),9)
        np.testing.assert_allclose(rank_aggregation([[0,2],[2,0]],[.7,.3]),[.3,.7])
        np.testing.assert_allclose(consensus([[0,2],[2,0]],[.7,.3]),[.3,.7])
        np.testing.assert_allclose(consensus([[1,1],[1,1]],[1,1]),[.5,.5])
    def test_novelty(self):
        for mode in ("median","maximum","rank","consensus"):
            m=ViewEngram(V,penalty=.2,fusion_mode=mode)
            m.observe(p(0,0));m.observe(p(3,3))
            self.assertEqual(len(m.components),2)
            self.assertEqual(m.predict(p(0,0))["id"],0)
            self.assertTrue(m.predict(p(20,20))["new"])
            r=ViewEngram.restore(m.snapshot())
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
