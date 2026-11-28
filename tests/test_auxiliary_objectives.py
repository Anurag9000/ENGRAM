import unittest,importlib.util
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch")
class Auxiliary(unittest.TestCase):
    def test_loss(self):
        import torch
        from src.objectives import pair_objective
        a=torch.tensor([[1.,2.]],requires_grad=True);b=torch.tensor([[2.,0.]])
        self.assertAlmostEqual(float(pair_objective(a,b,{"id":"mse"}).detach()),2.5)
        self.assertAlmostEqual(float(pair_objective(a,b,{"id":"l1"}).detach()),1.5)
        for kind in ("feature_kl","feature_js","feature_cross_entropy"):
            p={"id":kind,"categorical_feature":True}
            z=pair_objective(a,b,p)
            self.assertTrue(torch.isfinite(torch.autograd.grad(z.sum(),a)[0]).all())
            if kind!="feature_cross_entropy":self.assertAlmostEqual(float(pair_objective(a,a,p).detach()),0,places=6)
        with self.assertRaises(ValueError):pair_objective(a,b,{"id":"feature_kl"})
    def test_augment(self):
        import torch
        from src.objectives import augment_input
        x=torch.arange(16.).reshape(1,1,4,4).requires_grad_()
        y=augment_input(x,{"id":"center_mask","fraction":.5})
        self.assertTrue((y[...,1:3,1:3]==0).all())
        p={"id":"gaussian_noise","seed":7,"sigma":.1}
        torch.testing.assert_close(augment_input(x,p),augment_input(x,p))
        self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(),x)[0]).all())
    def test_typed(self):
        from src.views import output_kind
        self.assertEqual(output_kind({"source":"auxiliary_loss"},"dinov2_vitb14_reg"),"vector")
        with self.assertRaises(ValueError):output_kind({"source":"auxiliary_loss"},"identity")
