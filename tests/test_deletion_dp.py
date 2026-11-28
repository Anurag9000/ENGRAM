import unittest
import numpy as np
from src.deletion_dp import DeletionDP
from src.utils import fingerprint
class DeletionDPTests(unittest.TestCase):
    def test_prefix(self):
        m=DeletionDP(survival=.8,seed=2);x=np.random.default_rng(4).normal(size=(40,3))
        removed=0
        for z in x[:20]:
            h=fingerprint(m.snapshot());a=m.predict(z);self.assertEqual(h,fingerprint(m.snapshot()))
            e=m.observe(z,a);removed+=e["deleted_customers"]
        self.assertEqual(len(m.rows)+removed,20)
        r=DeletionDP.restore(m.snapshot())
        for z in x[20:]:
            self.assertEqual(m.predict(z),r.predict(z));self.assertEqual(m.observe(z),r.observe(z))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_cap(self):
        m=DeletionDP(survival=1,max_active=2);m.observe([1]);m.observe([2]);h=fingerprint(m.snapshot())
        with self.assertRaises(MemoryError):m.observe([3])
        self.assertEqual(h,fingerprint(m.snapshot()))
    def test_no_deletion(self):
        m=DeletionDP(survival=1,allocation="map")
        for _ in range(5):m.observe([0.])
        self.assertEqual(len(m.rows),5)
        p=m.predict([0.]);self.assertAlmostEqual(sum(p["probabilities"].values())+p["p_new"],1.)
