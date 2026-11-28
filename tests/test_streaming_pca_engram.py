import unittest,json
import numpy as np
from src.streaming_pca_engram import StreamingPCAEngram
from src.experiments import validate,make_learner,restore_learner
from src.utils import fingerprint
class StreamingPCA(unittest.TestCase):
    def test_full_rank_scatter(self):
        x=np.random.default_rng(4).normal(size=(20,3));m=StreamingPCAEngram(rank=3)
        for v in x:m.observe(v)
        np.testing.assert_allclose(m.mean,x.mean(0),atol=1e-10)
        D=x-x.mean(0)
        np.testing.assert_allclose(m.basis.T@np.diag(m.singular**2)@m.basis,D.T@D,atol=1e-9)
        self.assertEqual(m.discarded_scatter,0.)
    def test_truncated_restore(self):
        with open("configs/streaming_pca_engram.json") as f:cfg=json.load(f)
        m=make_learner(validate(cfg));x=np.random.default_rng(8).normal(size=(30,8))
        for v in x[:20]:
            before=fingerprint(m.snapshot());p=m.predict(v);self.assertEqual(before,fingerprint(m.snapshot()));m.observe(v,p)
        self.assertGreater(m.discarded_scatter,0)
        r=restore_learner(json.loads(json.dumps(m.snapshot())))
        for v in x[20:]:self.assertEqual(m.observe(v),r.observe(v))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
