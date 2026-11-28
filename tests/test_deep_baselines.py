import unittest,importlib.util
import numpy as np
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch")
class DeepBaselines(unittest.TestCase):
    def test_dec(self):
        from src.deep_baselines import dec,idec
        x=np.random.default_rng(42).normal(size=(24,4))
        for f in (dec,idec):
            a=f(x,2,latent=2,hidden=8,pretrain_epochs=1,epochs=1,batch_size=8)
            self.assertEqual(a.shape,(24,))
            self.assertTrue(np.isin(a,[0,1]).all())
