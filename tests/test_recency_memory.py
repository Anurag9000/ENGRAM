import unittest
import numpy as np
from src.recency_mixture import RecencyMixture
from src.engrams import Engram
from src.memory import select_bank
from src.utils import fingerprint

class RecencyMemory(unittest.TestCase):
    def test_recency(self):
        m=RecencyMixture(decay=1,decay_emission=True)
        m.observe([0])
        m.observe([0],{"id":0,"new":False})
        self.assertAlmostEqual(m.components[0].mass,1.5)
        self.assertAlmostEqual(m.components[0].stats.n,1.5)
        self.assertEqual(m.components[0].lifetime,2)
        r=RecencyMixture.restore(m.snapshot())
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        self.assertEqual(m.observe([2]),r.observe([2]))
    def test_memory(self):
        for p in ("central_diverse","reservoir","boundary","density","kcenter","central"):
            m=Engram(mode="hybrid",penalty=100,exemplars=3,memory_policy=p)
            for x in np.linspace(0,1,20):m.observe([x])
            self.assertEqual(len(m.components),1)
            self.assertEqual(len(m.components[0].examples),3)
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(Engram.restore(m.snapshot()).snapshot()))
    def test_zero_decay(self):
        a=RecencyMixture(decay=0,b0=.1)
        b=Engram(mode="dp_gmm",b0=.1,exemplars=0)
        for x in [[0],[1],[3],[0]]:
            self.assertEqual(a.predict(x)["id"],b.predict(x)["id"])
            a.observe(x);b.observe(x)
        self.assertAlmostEqual(a.predict([2])["p_new"],b.predict([2])["p_new"])
