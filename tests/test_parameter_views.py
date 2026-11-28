import unittest,importlib.util
import numpy as np
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch")
class ParameterViews(unittest.TestCase):
    def test_linear(self):
        import torch
        from src.parameter_geometry import feature_parameter_probe
        model=torch.nn.Linear(2,2,bias=False).double().eval()
        with torch.no_grad():model.weight.copy_(torch.eye(2,dtype=torch.float64))
        for p in model.parameters():p.requires_grad_(False)
        x=torch.tensor([[1.,2.]],dtype=torch.float64)
        old=model.weight.detach().clone()
        spec={"parameters":["weight"],"coordinates":[0,1],"source":"parameter_ntk"}
        a,_=feature_parameter_probe(model,x,spec)
        np.testing.assert_allclose(a,np.eye(2)*5)
        b,_=feature_parameter_probe(model,x,{**spec,"source":"parameter_ggn"})
        np.testing.assert_allclose(np.linalg.eigvalsh(b),[0,0,5,5],atol=1e-12)
        c,_=feature_parameter_probe(model,x,{**spec,"source":"parameter_virtual_update"})
        self.assertLess(c[1],c[0])
        d,_=feature_parameter_probe(model,x,{**spec,"source":"parameter_feature_fisher","categorical_feature":True})
        self.assertGreaterEqual(np.linalg.eigvalsh(d).min(),-1e-12)
        torch.testing.assert_close(model.weight,old)
        self.assertFalse(model.weight.requires_grad)
    def test_typed(self):
        from src.views import output_kind
        s={"source":"parameter_ntk","parameters":["weight"]}
        self.assertEqual(output_kind(s,"resnet_ssl"),"psd")
        with self.assertRaises(ValueError):output_kind(s,"identity")

    def test_sketch_matches_manual_projection(self):
        import torch
        from src.parameter_geometry import sketched_jacobian,feature_parameter_probe
        from src.neural_geometry import exact_jacobian
        theta=torch.tensor([1.,2.,3.,4.],dtype=torch.float64);fn=lambda z:torch.stack([z[0]+2*z[1],3*z[2]+4*z[3]])
        J,_=sketched_jacobian(fn,theta,dimension=7,seed=5)
        gen=torch.Generator().manual_seed(5);bins=torch.randint(7,(4,),generator=gen)
        signs=torch.randint(2,(4,),generator=gen).double()*2-1
        S=torch.zeros((4,7),dtype=torch.float64);S[torch.arange(4),bins]=signs
        torch.testing.assert_close(J,exact_jacobian(fn,theta)@S)
        model=torch.nn.Linear(2,2,bias=False).double().eval()
        for p in model.parameters():p.requires_grad_(False)
        spec={"parameters":["weight"],"coordinates":[0,1],"sketch_dimension":16,"categorical_feature":True}
        x=torch.tensor([[1.,2.]],dtype=torch.float64);old=model.weight.detach().clone()
        for name in ("parameter_sketch_ntk","parameter_sketch_ggn_trace","parameter_sketch_fisher_trace","parameter_sketch_spectrum"):
            value,_=feature_parameter_probe(model,x,{**spec,"source":name})
            self.assertTrue(np.isfinite(value).all())
            if name=="parameter_sketch_ntk":self.assertGreaterEqual(np.linalg.eigvalsh(value).min(),-1e-10)
        torch.testing.assert_close(model.weight,old)
