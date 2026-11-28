import unittest,importlib.util
import numpy as np
from src.neural_probes_extra import relu_nngp

class NNGP(unittest.TestCase):
    def test_kernel(self):
        x=np.eye(3)
        k=relu_nngp(x,depth=3)
        np.testing.assert_allclose(np.diag(k),[2/3]*3)
        self.assertGreater(np.linalg.eigvalsh(k).min(),0)

@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch")
class NeuralProbes(unittest.TestCase):
    def test_module(self):
        import torch
        from src.neural_probes_extra import module_probe
        m=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.ReLU(),torch.nn.LayerNorm(3)).eval()
        x=torch.tensor([[[-1.,2.],[1.,-2.]]])
        rows=lambda a:(a[0],"tokens")
        v,_=module_probe(m,m,x,{"source":"synaptic_contribution","module":"0","coordinate":1,"include_bias":True},rows)
        np.testing.assert_allclose(v.sum(1),m[0](x).detach()[0,:,1].numpy(),atol=1e-6)
        v,_=module_probe(m,m,x,{"source":"activation_derivative","module":"1"},rows)
        np.testing.assert_equal(v,(m[0](x)[0]>0).numpy())
        v,_=module_probe(m,m,x,{"source":"normalization_pre_post","module":"2"},rows)
        self.assertEqual(v.shape,(2,6))
    def test_attention(self):
        import torch
        from src.neural_probes_extra import attention_probability_gradient
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.qkv=torch.nn.Linear(2,6,bias=False);self.proj=torch.nn.Linear(2,2,bias=False)
            def forward(self,x):
                q,k,v=self.qkv(x).chunk(3,-1)
                p=(q@k.transpose(-2,-1)/2**.5).softmax(-1);p.retain_grad();self.p=p
                return self.proj(p@v)
        m=Tiny();x=torch.randn(1,3,2)
        q,_=attention_probability_gradient(m,m,x,{"heads":1,"qkv_module":"qkv","projection_module":"proj"},lambda y:y.square().sum())
        m(x).square().sum().backward()
        np.testing.assert_allclose(q,m.p.grad[0].numpy(),atol=1e-5)
    def test_derivatives(self):
        import torch
        from src.neural_probes_extra import directional_derivative,virtual_optimizer
        x=torch.tensor([2.]);d=torch.ones_like(x)
        self.assertAlmostEqual(float(directional_derivative(lambda z:z.pow(4).sum(),x,d,4)),24)
        q=virtual_optimizer(lambda z:z,lambda z:z.square().sum(),x,method="adam",step_size=.1)
        self.assertLess(float(q[1]),float(q[0]))
        torch.testing.assert_close(x,torch.tensor([2.]))
