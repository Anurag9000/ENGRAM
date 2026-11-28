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
