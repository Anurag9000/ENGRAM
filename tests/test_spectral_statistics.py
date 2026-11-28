import unittest
import numpy as np
from src import spectral_statistics as s
from src.views import ViewExtractor
class SpectralStats(unittest.TestCase):
    def test_spectrum(self):
        t=np.arange(64);x=np.cos(2*np.pi*t/16)+np.cos(4*np.pi*t/16)
        b=s.bispectrum(x,bins=[[1,1]],segment=16)
        self.assertGreater(b[0],0)
        self.assertAlmostEqual(s.bicoherence(x,bins=[[1,1]],segment=16)[0],1)
        self.assertEqual(s.trispectrum(x,bins=[[1,1,1]],segment=16).shape,(2,))
    def test_shape(self):
        self.assertEqual(s.fuzzy_entropy(np.ones(10)),0.)
        self.assertTrue(np.isfinite(s.hurst(np.random.default_rng(1).normal(size=128))))
        a=np.c_[np.arange(20),np.zeros(20)]
        np.testing.assert_allclose(s.local_tangent(a,rank=1),[1])
    def test_view(self):
        v=[{"id":"b","expression":{"op":"stat.bispectrum","input":{"op":"scalar_sample","input":{"source":"embedding"}}},"distance":"dist.l2"}]
        self.assertEqual(ViewExtractor(None,v).extract(np.arange(64))[0].shape,(6,))
