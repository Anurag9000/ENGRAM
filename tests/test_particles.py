import unittest
import numpy as np
from src.particle_mixture import ParticleMixture
from src.mixtures import nig_predictive
from src.statistics import Moments
from src.utils import fingerprint

class Particles(unittest.TestCase):
    def test_first(self):
        m=ParticleMixture(particles=4)
        x=np.array([.1,.2])
        p=m.predict(x)
        self.assertAlmostEqual(p["log_predictive"],nig_predictive(x,Moments.empty(2)))
        self.assertAlmostEqual(p["p_new"],1)
        r=m.observe(x);self.assertAlmostEqual(r["posterior_mean_components"],1)
    def test_restore(self):
        m=ParticleMixture(particles=8,discount=.2)
        for x in [[0,0],[1,1],[2,2],[4,4]]:m.observe(x)
        r=ParticleMixture.restore(m.snapshot())
        for x in [[0,0],[5,5],[1,1]]:
            self.assertEqual(m.observe(x),r.observe(x))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        self.assertAlmostEqual(np.exp(m.logw).sum(),1)
        self.assertTrue(all(sum(s.n for s in p.components)==m.time for p in m.states))
    def test_budget(self):
        m=ParticleMixture(particles=2,max_state_bytes=300)
        with self.assertRaises(MemoryError):m.observe([0,0,0])
        self.assertEqual(m.time,0)
