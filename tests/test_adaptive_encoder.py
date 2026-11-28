import unittest
import numpy as np
from src.adaptive_encoder import AdaptiveEncoder
from src.utils import fingerprint

class AdaptiveEncoderTests(unittest.TestCase):
    def test_resume(self):
        m=AdaptiveEncoder(latent=3,replay=2)
        for x in [[0.,1.],[1.,0.],[3.,3.],[0.,1.]]:
            s=fingerprint(m.snapshot());p=m.predict(x)
            self.assertEqual(s,fingerprint(m.snapshot()))
            m.observe(x,p)
        self.assertEqual(sum(c.n for c in m.components),4)
        r=AdaptiveEncoder.restore(m.snapshot())
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        self.assertEqual(m.observe([1.,1.]),r.observe([1.,1.]))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_adaptation(self):
        a=AdaptiveEncoder(latent=2,lr=.05,penalty=100.)
        b=AdaptiveEncoder(latent=2,lr=.05,penalty=100.,train_encoder=False)
        x=np.array([.5,1.])
        losses=[]
        for _ in range(30):
            losses.append(a.observe(x)["reconstruction_loss"]);b.observe(x)
        self.assertLess(losses[-1],losses[0])
        self.assertFalse(np.array_equal(a.weights[0],b.weights[0]))
        np.testing.assert_equal(b.weights[0],b._initial(2)[0])
    def test_budget(self):
        m=AdaptiveEncoder(max_state_bytes=256,latent=4)
        with self.assertRaises(MemoryError):m.observe([0.,1.])
        self.assertEqual(m.time,0)
