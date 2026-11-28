import unittest
import numpy as np
from src.variational import VariationalDP
from src.utils import fingerprint

class Variational(unittest.TestCase):
    def test_mass_and_resume(self):
        m=VariationalDP(truncation=8,b0=.1)
        for x in [[0,0],[1,1],[4,4],[1,1]]:m.observe(x)
        self.assertAlmostEqual(sum(c.mass for c in m.factors),4)
        p=m.predict([0,0],False)
        self.assertAlmostEqual(sum(p["probabilities"].values()),1)
        r=VariationalDP.restore(m.snapshot())
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        self.assertEqual(m.observe([2,2]),r.observe([2,2]))
    def test_capacity(self):
        m=VariationalDP(truncation=8,max_state_bytes=500)
        with self.assertRaises(MemoryError):m.observe([0,0])
        self.assertEqual(m.time,0)
