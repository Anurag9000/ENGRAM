import unittest
import numpy as np
from src.mixtures import nig_predictive,nig_predictive_many
from src.statistics import Moments
from src.engrams import Engram

class VectorizedDP(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(42);ms=[]
        for n in [0,1,4,20,100]:
            m=Moments.empty(16)
            for x in rng.normal(size=(n,16)):m.add(x)
            ms.append(m)
        x=rng.normal(size=16)
        expected=[nig_predictive(x,m) for m in ms]
        np.testing.assert_allclose(nig_predictive_many(x,ms,batch_size=2),expected,rtol=1e-12,atol=1e-12)
        with self.assertRaises(MemoryError):nig_predictive_many(x,ms,max_work_bytes=1)
    def test_trajectory(self):
        rng=np.random.default_rng(43)
        for mode in ("dp_gmm","pitman_yor"):
            a=Engram(mode=mode,b0=.1,alpha=4,exemplars=0)
            b=Engram(mode=mode,b0=.1,alpha=4,exemplars=0,score_batch_size=8)
            for x in rng.normal(size=(40,6)):
                p,q=a.predict(x),b.predict(x)
                self.assertEqual(p["id"],q["id"])
                self.assertEqual(p["new"],q["new"])
                if p["probabilities"]:
                    np.testing.assert_allclose(list(p["probabilities"].values()),list(q["probabilities"].values()),rtol=1e-10,atol=1e-12)
                a.observe(x,p);b.observe(x,q)
            self.assertEqual(a.snapshot()["components"],b.snapshot()["components"])
