import unittest
import numpy as np
from src.coreset_stream import MergeReduce
from src.utils import fingerprint

class MergeReduceTests(unittest.TestCase):
    def test_mass(self):
        m=MergeReduce(capacity=3,max_levels=8)
        x=np.random.default_rng(4).normal(size=(50,4))
        for i,z in enumerate(x,1):
            event=m.observe(z)
            self.assertEqual(event["represented_mass"],i)
            self.assertIn(event["id"],m.components)
            self.assertEqual(len(m.components),len(set(m.components)))
            for j,b in m.levels.items():self.assertEqual(b.weights.sum(),2**j)
        mean=sum(b.weights@b.centers for b in m.levels.values())/len(x)
        np.testing.assert_allclose(mean,x.mean(0),atol=1e-12)
        s=fingerprint(m.snapshot());m.predict(x[0]);self.assertEqual(s,fingerprint(m.snapshot()))
        r=MergeReduce.restore(m.snapshot())
        self.assertEqual(m.observe(x[0]),r.observe(x[0]))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_capacity(self):
        m=MergeReduce(capacity=2,max_levels=2)
        for _ in range(3):m.observe([0,0])
        before=fingerprint(m.snapshot())
        with self.assertRaises(MemoryError):m.observe([0,0])
        self.assertEqual(before,fingerprint(m.snapshot()))
        with self.assertRaises(MemoryError):MergeReduce(max_state_bytes=256).observe([0,0])
