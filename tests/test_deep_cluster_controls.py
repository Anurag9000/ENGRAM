import unittest,importlib.util
import numpy as np

@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch")
class DeepControls(unittest.TestCase):
    def test_objectives(self):
        import torch
        from src.deep_cluster_controls import iic_loss,scan_loss
        a=torch.eye(2);uniform=torch.ones_like(a)/2
        self.assertAlmostEqual(float(iic_loss(a,a)),-np.log(2),places=6)
        self.assertAlmostEqual(float(iic_loss(uniform,uniform)),0.,places=6)
        self.assertLess(float(scan_loss(a,a)),float(scan_loss(a,a.flip(0))))
        logits=torch.tensor([[.2,.1],[.5,.3]],requires_grad=True)
        loss=iic_loss(logits.softmax(1),a)+scan_loss(logits.softmax(1),a)
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss,logits)[0]).all())
    def test_offline(self):
        from src.clustering import offline
        rng=np.random.default_rng(42);x=np.r_[rng.normal(0,.1,(12,4)),rng.normal(3,.1,(12,4))]
        for name,extra in (("iic_vectors",{}),("scan_vectors",{"neighbors":3}),("deepcluster_vectors",{"inner_epochs":1,"latent":3})):
            y=offline(name,x,k=2,epochs=2,hidden=8,batch_size=8,**extra)
            self.assertEqual(y.shape,(24,))
            self.assertTrue(np.isin(y,[0,1]).all())
