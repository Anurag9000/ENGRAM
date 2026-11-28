import unittest
import numpy as np
from src.expert_multiview import ALGORITHMS,expert_fit
from src.multiview_controls import ALGORITHMS as ALL
class ExpertMultiview(unittest.TestCase):
    def test_controls(self):
        rng=np.random.default_rng(2);x=np.r_[rng.normal(0,.1,(10,2)),rng.normal(4,.1,(10,2))]
        views=[x,x[:,:1]]
        for name,fn in ALGORITHMS.items():
            y=fn(views,k=2)
            self.assertEqual(y.shape,(20,))
            self.assertTrue(np.isin(y,[0,1]).all())
            self.assertIs(fn,ALL[name])
    def test_experts(self):
        x=np.random.default_rng(1).normal(size=(30,3))
        for mode in ("product","mixture"):
            r=expert_fit([x,x[:,:1]],2,mode,iterations=8)
            np.testing.assert_allclose(r["responsibilities"].sum(1),1)
            self.assertTrue(np.isfinite(r["trace"]).all())
            self.assertGreaterEqual(np.min(np.diff(r["trace"]),initial=0),-1e-5)
