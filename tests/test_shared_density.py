import unittest
from src.shared_density import SharedDensity
from src.utils import fingerprint
class SharedTests(unittest.TestCase):
    def test_overlap(self):
        m=SharedDensity(radius=1.,decay=.001,maintenance=1,min_mass=1.5,edge_threshold=.1)
        m.observe([0]);m.observe([1.5])
        for _ in range(8):m.observe([.75])
        self.assertEqual(len(m.nodes),2)
        self.assertTrue(m.edges)
        self.assertEqual(len(m.components),1)
        r=SharedDensity.restore(m.snapshot())
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        self.assertEqual(m.observe([.75]),r.observe([.75]))
    def test_budget(self):
        m=SharedDensity(max_nodes=1,radius=.1)
        m.observe([0]);self.assertEqual(m.observe([2])["kind"],"capacity_reject")
    def test_prefix(self):
        m=SharedDensity()
        m.observe([0]);s=fingerprint(m.snapshot());m.predict([1])
        self.assertEqual(fingerprint(m.snapshot()),s)
