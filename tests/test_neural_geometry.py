import unittest
import importlib.util

@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch optional in fast CPU CI")
class NeuralGeometry(unittest.TestCase):
    def test_quadratic(self):
        import torch
        from src.neural_geometry import hessian_trace,hessian_spectrum,jacobian_frobenius2,integrated_gradients
        x=torch.tensor([1.,2.,3.],dtype=torch.float64)
        f=lambda z:(z*z).sum()
        self.assertAlmostEqual(float(hessian_trace(f,x,4)),6.)
        nodes,weights=hessian_spectrum(f,x,3)
        self.assertAlmostEqual(float((nodes*weights).sum()),2.)
        self.assertAlmostEqual(float(jacobian_frobenius2(lambda z:2*z,x,4)),12.)
        torch.testing.assert_close(integrated_gradients(f,x),x*x)
    def test_fisher(self):
        import torch
        from src.neural_geometry import model_fisher
        x=torch.zeros(2,dtype=torch.float64)
        F=model_fisher(lambda z:z,x)
        torch.testing.assert_close(F,torch.tensor([[.25,-.25],[-.25,.25]],dtype=x.dtype))
    def test_frozen_activation(self):
        import torch
        from src.neural_geometry import activation_gradient
        m=torch.nn.Sequential(torch.nn.Linear(2,2,bias=False),torch.nn.ReLU())
        with torch.no_grad():m[0].weight.copy_(torch.eye(2))
        for p in m.parameters():p.requires_grad_(False)
        a,g=activation_gradient(m,m,torch.ones(1,2),"0",lambda y:y.sum())
        torch.testing.assert_close(a,torch.ones_like(a));torch.testing.assert_close(g,torch.ones_like(g))
        self.assertFalse(m[0].weight.requires_grad)
