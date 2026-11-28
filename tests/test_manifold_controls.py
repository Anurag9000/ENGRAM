import unittest
import numpy as np
from src.manifold_controls import diffusion_map,subclu
from src.clustering import offline
class ManifoldControls(unittest.TestCase):
    def test_diffusion(self):
        rng=np.random.default_rng(2);x=np.r_[rng.normal(0,.05,(12,3)),rng.normal(3,.05,(12,3))]
        z=diffusion_map(x,dimension=2)
        self.assertEqual(z.shape,(24,2))
        self.assertTrue(np.isfinite(z).all())
        y=offline("diffusion_map_clustering",x,k=2,dimension=2)
        self.assertNotEqual(y[0],y[-1])
    def test_subspace(self):
        rng=np.random.default_rng(3);x=np.r_[rng.normal(0,.03,(10,2)),rng.normal(2,.03,(10,2))]
        out=subclu(x,eps=.2,min_samples=3,max_order=2)
        self.assertTrue(any(v["features"]==[0,1] and len(v["clusters"])==2 for v in out))
        for method in ("ridge_subspace","sparse_subspace","spectral_subspace"):
            kw={"rank":2} if method=="spectral_subspace" else {}
            self.assertEqual(offline(method,x,k=2,**kw).shape,(20,))
