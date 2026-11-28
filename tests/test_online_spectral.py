import unittest
import numpy as np
from src.online_spectral import OnlineSpectral
from src.incremental_projection import incremental_pca,manifold_signature,gaussian_mdl_quantized
from src.utils import fingerprint
class OnlineSpectralTests(unittest.TestCase):
    def test_prefix(self):
        x=np.random.default_rng(2).normal(size=(32,4));m=OnlineSpectral(k=2,landmarks=8,rank=3)
        for a in x[:20]:
            before=fingerprint(m.snapshot());pred=m.predict(a)
            self.assertEqual(before,fingerprint(m.snapshot()));m.observe(a,pred)
        r=OnlineSpectral.restore(m.snapshot())
        for a in x[20:]:
            self.assertEqual(m.predict(a),r.predict(a));m.observe(a);r.observe(a)
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        self.assertEqual(len(m.components),2)
        self.assertEqual(m.embed(x).shape,(32,3))
    def test_representation(self):
        x=np.arange(20.)[:,None]
        self.assertEqual(incremental_pca(x,rank=1,batch_size=4).shape,(20,1))
        np.testing.assert_allclose(manifold_signature(x,neighbors=2),manifold_signature(x+4,neighbors=2))
        self.assertTrue(np.isfinite(gaussian_mdl_quantized(x)))
