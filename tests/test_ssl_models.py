import unittest,importlib.util,tempfile,copy
from pathlib import Path
import numpy as np
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional torch")
class SSLTests(unittest.TestCase):
    def test_models(self):
        import torch
        from src.ssl_models import MODES,fit_ssl,SSLEncoder
        from src.generative_models import tensor_hash
        from src.views import ViewExtractor
        from src.experiments import DEFAULT,run
        x=np.random.default_rng(4).normal(size=(12,4))
        with tempfile.TemporaryDirectory() as tmp:
            for kind in MODES:
                spec={"id":kind,"input_dim":4,"hidden":8,"latent":3,"queue_size":8}
                m,trace=fit_ssl(spec,x,epochs=2,batch_size=4)
                self.assertTrue(np.isfinite(trace).all())
                p=Path(tmp)/(kind+".pt");torch.save(m.state_dict(),p)
                spec.update(checkpoint=str(p),sha256=tensor_hash(p),provenance="synthetic fixture")
                enc=SSLEncoder(spec)
                self.assertEqual(enc.extract(x).shape,(12,3))
                views=[{"id":"g","expression":{"source":"input_gradient"},"distance":"dist.l2"}]
                self.assertEqual(ViewExtractor(enc,views,kind).extract(x[0])[0].shape,(4,))
                if kind=="simclr":
                    c=copy.deepcopy(DEFAULT);c["output"]=tmp;c["data"].update(n=40,d=4,stream_n=20,development_n=10,calibration_n=10);c["model"]=spec
                    _,s=run(c);self.assertFalse(s["official_test_evaluated"])
