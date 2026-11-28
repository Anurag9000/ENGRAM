import unittest,importlib.util,tempfile,copy
from pathlib import Path
import numpy as np
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional torch")
class StructuredTests(unittest.TestCase):
    def test_models(self):
        import torch
        from src.structured_models import MODES,SOURCES,fit_structured,StructuredEncoder
        from src.generative_models import tensor_hash
        from src.views import ViewExtractor
        from src.experiments import DEFAULT,run
        x=np.random.default_rng(4).normal(size=(12,8))
        with tempfile.TemporaryDirectory() as tmp:
            for kind in MODES:
                spec={"id":kind,"input_dim":8,"hidden":6,"latent":3,"positions":4,"adjacency":np.ones((4,4)).tolist()}
                m,trace=fit_structured(spec,x,epochs=2,batch_size=4)
                self.assertTrue(np.isfinite(trace).all())
                p=Path(tmp)/(kind+".pt");torch.save(m.state_dict(),p)
                spec.update(checkpoint=str(p),sha256=tensor_hash(p),provenance="synthetic fixture")
                enc=StructuredEncoder(spec);self.assertEqual(enc.extract(x).shape,(12,3))
                for source,typ in SOURCES[kind].items():
                    z,align=enc.probe(x[0],{"source":source});self.assertTrue(np.isfinite(z).all())
                    if typ=="empirical_set":self.assertEqual(z.shape[0],4);self.assertTrue(align)
                    else:self.assertEqual(z.ndim,1)
                if kind=="rnn":
                    v=[{"id":"h","expression":{"op":"mean","input":{"source":"rnn_hidden"}},"distance":"dist.l2"}]
                    self.assertEqual(ViewExtractor(enc,v,kind).extract(x[0])[0].shape,(6,))
                    c=copy.deepcopy(DEFAULT);c["output"]=tmp;c["data"].update(n=40,d=8,stream_n=20,development_n=10,calibration_n=10);c["model"]=spec
                    _,s=run(c);self.assertFalse(s["official_test_evaluated"])
                if kind=="moe":self.assertAlmostEqual(float(enc.probe(x[0],{"source":"moe_route"})[0].sum()),1,places=6)
