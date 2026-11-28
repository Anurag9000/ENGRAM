import importlib.util,unittest,tempfile,json
import numpy as np
from src.deep_image import train_images,METHODS
from src.deep_image_experiment import synthetic_images,run_deep_image
from src.registry import resolve
@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional torch")
class DeepImageTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.threads=torch.get_num_threads();torch.set_num_threads(1)
    def tearDown(self):
        import torch
        torch.set_num_threads(self.threads)
    def test_all_methods(self):
        x,_=synthetic_images(12,8)
        for method in METHODS:
            with self.subTest(method=method):
                r=train_images(x,method,k=2,hidden=4,latent=4,epochs=1,
                    pretrain_epochs=1,batch_size=6,neighbors=2,confidence=.5,local_crops=1)
                self.assertEqual(r["assignments"].shape,(12,))
                self.assertTrue(np.isfinite(r["losses"]).all());self.assertTrue(r["losses"])
                self.assertTrue(((r["assignments"]>=0)&(r["assignments"]<2)).all())
                self.assertIn("encoder",r["state"])
                self.assertEqual(resolve("cluster."+method).mode,"offline")
    def test_runner(self):
        with open("configs/deep_image_smoke.json") as f:s=json.load(f)
        with tempfile.TemporaryDirectory() as d:
            s["output"]=d
            root,out=run_deep_image(s,"iic")
            self.assertFalse(out["prequential"]);self.assertFalse(out["official_test_evaluated"])
            self.assertTrue((root/"model.pt").is_file())
            self.assertEqual(json.loads((root/"status.json").read_text())["state"],"completed")
