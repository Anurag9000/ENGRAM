import unittest,importlib.util
import numpy as np
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch")
class DeepMixture(unittest.TestCase):
    def test_balance(self):
        import torch
        from src.deep_mixture_controls import balanced_codes
        q=balanced_codes(torch.tensor([[1.,0.],[0.,1.],[.5,.5]]),iterations=40)
        torch.testing.assert_close(q.sum(1),torch.ones(3))
        torch.testing.assert_close(q.sum(0),torch.ones(2)*1.5)
    def test_controls(self):
        from src.clustering import offline
        x=np.random.default_rng(4).normal(size=(24,4))
        for name,extra in (("swav_vectors",{}),("vade_vectors",{"pretrain_epochs":1})):
            p=offline(name,x,k=2,epochs=2,hidden=8,latent=2,batch_size=8,**extra)
            self.assertEqual(p.shape,(24,))
            self.assertTrue(np.isin(p,[0,1]).all())
