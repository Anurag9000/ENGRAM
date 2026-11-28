import unittest,importlib.util
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch")
class ParameterGeometry(unittest.TestCase):
    def test_exact(self):
        import torch
        from src.parameter_geometry import ntk,ggn,virtual_update,jacobian_spectrum,parameter_fisher
        x=torch.tensor([1.,2.],dtype=torch.float64)
        f=lambda z,a:z*a
        torch.testing.assert_close(ntk(f,x,x,x),torch.diag(x*x))
        torch.testing.assert_close(ggn(lambda z:2*z,lambda y:(y*y).sum()/2,x),4*torch.eye(2,dtype=x.dtype))
        torch.testing.assert_close(jacobian_spectrum(lambda z:2*z,x),torch.ones_like(x)*2)
        out=virtual_update(lambda z:z,lambda y:(y*y).sum(),x,.1)
        self.assertLess(float(out[1]),float(out[0]))
        torch.testing.assert_close(parameter_fisher(lambda z:z,torch.zeros_like(x)),torch.tensor([[.25,-.25],[-.25,.25]],dtype=x.dtype))
