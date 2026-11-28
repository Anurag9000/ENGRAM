import unittest,importlib.util,tempfile,copy
import numpy as np
from pathlib import Path
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional torch")
class GenerativeModels(unittest.TestCase):
    def test_models(self):
        import torch
        from src.generative_models import MODES,fit_auxiliary,GenerativeEncoder,tensor_hash,SOURCES
        from src.views import ViewExtractor
        x=np.random.default_rng(1).normal(size=(12,4)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            for kind in MODES:
                spec={"id":kind,"input_dim":4,"hidden":8,"latent":2}
                model,trace=fit_auxiliary(spec,x,epochs=2,batch_size=4)
                self.assertTrue(np.isfinite(trace).all())
                p=Path(tmp)/(kind+".pt");torch.save(model.state_dict(),p)
                spec.update(checkpoint=str(p),sha256=tensor_hash(p),provenance="tiny synthetic fixture")
                enc=GenerativeEncoder(spec)
                a=enc.extract(x)
                np.testing.assert_allclose(a[0],enc.extract(x[:1])[0],atol=2e-6)
                for source in SOURCES[kind]:
                    v=ViewExtractor(enc,[{"id":"p","expression":{"source":source},"distance":"dist.l2"}],kind).extract(x[0])[0]
                    self.assertEqual(v.ndim,1);self.assertTrue(np.isfinite(v).all())
                if kind=="normalizing_flow":
                    a=torch.as_tensor(x);z,ld=model.flow(a);b,ild=model.flow(z,inverse=True)
                    torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5);torch.testing.assert_close(ld,-ild)
    def test_runner(self):
        import torch
        from src.generative_models import build,tensor_hash
        from src.experiments import DEFAULT,run
        with tempfile.TemporaryDirectory() as tmp:
            spec={"id":"autoencoder","input_dim":4,"latent":2,"hidden":8}
            p=Path(tmp)/"a.pt";torch.save(build(spec).state_dict(),p)
            c=copy.deepcopy(DEFAULT);c["output"]=tmp;c["data"].update(n=40,stream_n=20,development_n=10,calibration_n=10,d=4)
            c["model"]={**spec,"checkpoint":str(p),"sha256":tensor_hash(p),"provenance":"untrained test fixture"}
            _,out=run(c)
            self.assertFalse(out["official_test_evaluated"])
