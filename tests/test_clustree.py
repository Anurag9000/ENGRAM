import unittest
import numpy as np
from src.clustree import ClusTree
class TestClusTree(unittest.TestCase):
    def test_split_buffer_and_mass(self):
        m=ClusTree(fanout=2,radius=.01,insertion_budget=1,idle_budget=0,decay=.03)
        for i in range(15):
            p=m.predict([i*1.,0.]);before=m.snapshot()
            self.assertEqual(before,m.snapshot())
            e=m.observe([i*1.,0.],p)
            self.assertAlmostEqual(e["root_mass"],sum(np.exp(-.03*j) for j in range(i+1)),places=9)
            self.assertAlmostEqual(sum(c["mass"] for c in m.cut()),e["root_mass"],places=9)
        self.assertGreater(m.root.level,0)
        self.assertTrue(any(e.buffer is not None for e in m._entries()))
        r=ClusTree.restore(m.snapshot())
        self.assertEqual(m.observe([42.,0.]),r.observe([42.,0.]))
        self.assertEqual(m.snapshot(),r.snapshot())
    def test_idle_and_bound(self):
        m=ClusTree(fanout=2,radius=.01,insertion_budget=1,idle_budget=8,max_depth=2,max_entries=40)
        for i in range(80):
            e=m.observe([float(i),0.])
            self.assertAlmostEqual(e["root_mass"],sum(np.exp(-.005*j) for j in range(i+1)),places=9)
            self.assertLessEqual(m.root.level,2)
            self.assertLessEqual(m.nbytes(),m.params["max_state_bytes"])
        self.assertTrue(m.components)
