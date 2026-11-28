import unittest
from src.stream_grid import GridStream
from src.utils import fingerprint
class GridTests(unittest.TestCase):
    def test_connect(self):
        m=GridStream(width=1,dense=2,sparse=.01,decay=.001,maintenance=1)
        for x in [[.1],[1.1],[5.1]]*4:m.observe(x)
        self.assertEqual(len(set(m.groups.values())),2)
        self.assertEqual(m.predict([.1])["id"],m.predict([1.1])["id"])
        self.assertNotEqual(m.predict([.1])["id"],m.predict([5.1])["id"])
        r=GridStream.restore(m.snapshot())
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_prune(self):
        m=GridStream(mode="d_stream_sparse_micro",width=1,decay=1,dense=2,sparse=.2,maintenance=1)
        m.observe([5])
        for _ in range(5):m.observe([0])
        self.assertNotIn((5,),m.cells)
    def test_budget(self):
        m=GridStream(max_cells=1)
        m.observe([0]);self.assertEqual(m.observe([10])["kind"],"capacity_reject")
