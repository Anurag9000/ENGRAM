import unittest,copy,tempfile
import numpy as np
from src import representation_extensions as r
from src.data import apply_shift
from src.experiments import DEFAULT
from src.subspace_experiment import run_subspace
from src.views import ViewExtractor
class Representations(unittest.TestCase):
    def test_tensor(self):
        x=np.arange(12.).reshape(2,2,3)
        np.testing.assert_allclose(r.tucker_tensor(x,[2,2,3]),x,atol=1e-12)
        np.testing.assert_allclose(r.tensor_train(x,[2,3]),x,atol=1e-12)
    def test_sequence(self):
        np.testing.assert_equal(r.trajectory([1,2,3,4],embedding=2),[[1,2],[2,3],[3,4]])
        self.assertAlmostEqual(r.spectral_measure(np.arange(16.)).sum(),1)
        np.testing.assert_allclose(r.functional_curve([0,1],3),[0,.5,1])
    def test_graph(self):
        h=r.hypergraph([[1,0],[1,1],[0,1]])
        self.assertEqual(h.shape,(3,2))
        np.testing.assert_allclose(r.hypergraph_affinity(h),[[.5,.5,0],[.5,1,.5],[0,.5,.5]])
        a=np.array([[0,1],[1,0]]);self.assertEqual(r.multiplex_graph(a,a).shape,(4,4))
    def test_shift(self):
        x=np.arange(10*4,dtype=float).reshape(10,4);ids=np.arange(2,8)
        for kind in ("variance","heavy_tail","outlier","autocorrelation","mean","missing_zero"):
            z=apply_shift(x,ids,kind,seed=1)
            np.testing.assert_equal(z[[0,1,8,9]],x[[0,1,8,9]])
        y=np.random.default_rng(2).integers(0,256,size=(10,8,8,3),dtype=np.uint8)
        for kind in ("blur","rotation","resolution","color","combined"):
            z=apply_shift(y,ids,kind)
            self.assertEqual(z.shape,y.shape)
            np.testing.assert_equal(z[[0,1,8,9]],y[[0,1,8,9]])
    def test_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=copy.deepcopy(DEFAULT);c["output"]=tmp;c["data"].update(n=40,stream_n=20,development_n=10,calibration_n=10,d=3)
            root,s=run_subspace(c,{"max_order":2,"eps":.3,"min_samples":2})
            self.assertTrue((root/"catalog.json").exists())
            self.assertFalse(s["semantic_partition"])
