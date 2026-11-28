import unittest
import numpy as np
from src.indexed_engrams import IndexedEngram,ProjectionIndex
from src.utils import fingerprint
class IndexedTests(unittest.TestCase):
    def test_index(self):
        q=ProjectionIndex(3,tables=4,projections=2,width=.1)
        x=np.zeros(3);y=np.ones(3)*100
        q.update(2,x);self.assertIn(2,q.query(x))
        q.update(2,y);self.assertNotIn(2,q.query(x));self.assertIn(2,q.query(y))
    def test_resume_and_novelty(self):
        m=IndexedEngram(penalty=.2,index_tables=3,index_width=.1,audit_every=1)
        for x in [[0,0],[3,3],[0,.05],[3,3.05]]:
            a=m.predict(x);s=fingerprint(m.snapshot())
            self.assertEqual(s,fingerprint(m.snapshot()))
            m.observe(x,a)
        self.assertTrue(m.predict([20,20])["new"])
        r=IndexedEngram.restore(m.snapshot())
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        self.assertEqual(m.observe([0,.1]),r.observe([0,.1]))
    def test_capacity(self):
        with self.assertRaises(ValueError):IndexedEngram(max_state_bytes=100)
    def test_index_budget(self):
        m=IndexedEngram(max_state_bytes=512)
        with self.assertRaises(MemoryError):m.observe([0,0])
        self.assertEqual(m.time,0)
