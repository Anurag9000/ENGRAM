import tempfile,unittest
from pathlib import Path
from copy import deepcopy
import numpy as np
from src.experiments import DEFAULT,cached_feature_fn,validate

class BatchCache(unittest.TestCase):
    def test_batch_reuse(self):
        with tempfile.TemporaryDirectory() as root:
            c=deepcopy(DEFAULT);c["cache"]={"enabled":True,"root":root,"batch_size":4}
            sizes=[]
            def batch(x):
                sizes.append(len(x));return [np.asarray(a)*2 for a in x]
            fn=cached_feature_fn(c,lambda x:np.asarray(x)*2,"test",False,batch)
            self.assertEqual(fn.warm([np.array([i]) for i in range(5)]),5)
            self.assertEqual(sizes,[4,4])
            np.testing.assert_equal(fn(np.array([3])),[6])
            self.assertEqual(sizes,[4,4])
            np.testing.assert_equal(fn(np.array([7])),[14])
            self.assertEqual(sizes,[4,4,4])
            self.assertEqual(len(list(Path(root).rglob("*.npz"))),6)
    def test_config_validation(self):
        c=deepcopy(DEFAULT);c["model"]={"id":"dinov2_vitb14_reg","revision":"main"}
        with self.assertRaises(ValueError):validate(c)
