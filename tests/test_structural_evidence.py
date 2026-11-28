import unittest
import numpy as np
from src.structural_evidence import merge_holdout,split_holdout
from src.view_engrams import ViewEngram
from src.utils import fingerprint
V=[{"id":"a","expression":{"source":"embedding"},"distance":"dist.l2sq"}]
def p(x):return (np.array([x],float),)
def distance(a,b):return float(np.sum((a[0]-b[0])**2))
class StructuralEvidence(unittest.TestCase):
    def test_heldout(self):
        a=list(map(p,[0,.01,.02,.03,.04,.05]))
        self.assertIsNotNone(merge_holdout(a,a,distance,4,1.,.05,.01))
        self.assertIsNone(merge_holdout(a,list(map(p,[5,5.01,5.02,5.03,5.04,5.05])),distance,4,1.,.05,.01))
        groups,e=split_holdout(list(map(p,[0,0.1,5,5.1,0.2,5.2,0.3,5.3])),distance,2)
        self.assertEqual(sorted(map(len,groups)),[4,4]);self.assertGreater(e["holdout_gain"],.5)
    def test_approximate_rebuild_records_loss(self):
        m=ViewEngram(V,penalty=100,exemplars=8,split_every=12,split_gain=.2,split_min_support=2,
                     structural_evidence="heldout_vector",approximate_split=True)
        for x in [0,.1,5,5.1,0.2,5.2,0.3,5.3,.15,5.15,.25,5.25]:e=m.observe(p(x))
        self.assertIn("split",e);self.assertTrue(e["split"]["approximate_rebuild"])
        self.assertEqual(sum(c.n for c in m.components)+e["split"]["unrepresented_parent_support"],12)
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(ViewEngram.restore(m.snapshot()).snapshot()))
    def test_pressure_retirement(self):
        m=ViewEngram(V,penalty=.1,max_components=2,dormant_after=2,retire_on_pressure=True)
        m.observe(p(0));m.observe(p(3));m.observe(p(3));e=m.observe(p(6))
        self.assertEqual(e["retire"]["parents"],[0]);self.assertEqual(e["id"],2)
        self.assertEqual(sorted(c.id for c in m.components),[1,2])
