import unittest
import numpy as np
from src.sketches import CountMin,CompactorQuantiles
from src.tensor_geometry import hosvd,tucker_reconstruct,tt_svd,tt_reconstruct
from src.views import ViewExtractor
from src.utils import fingerprint

class SketchTensor(unittest.TestCase):
    def test_count_min(self):
        m=CountMin(128,4);n=CountMin(128,4)
        m.update("a",3);n.update("a",2);n.update("b",7);m.merge(n)
        self.assertGreaterEqual(m.estimate("a"),5);self.assertGreaterEqual(m.estimate("b"),7)
        self.assertEqual(m.total,12)
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(CountMin.restore(m.snapshot()).snapshot()))
    def test_compactor(self):
        m=CompactorQuantiles(capacity=32)
        for i in range(1000):m.update(i)
        self.assertEqual(m.mass(),1000)
        self.assertLess(abs(m.quantile(.5)-499.5),100)
        n=CompactorQuantiles.restore(m.snapshot())
        m.update(1000);n.update(1000)
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(n.snapshot()))
    def test_tensor(self):
        a=np.arange(24.).reshape(2,3,4)
        c,f=hosvd(a,[2,3,4])
        np.testing.assert_allclose(tucker_reconstruct(c,f),a,atol=1e-10)
        np.testing.assert_allclose(tt_reconstruct(tt_svd(a,[2,4])),a,atol=1e-10)
        view=[{"id":"tt","expression":{"op":"matrix.tensor_train","input":{"op":"tensor_reshape","input":{"source":"embedding"},"params":{"shape":[2,3,4]}},"params":{"ranks":[2,4]}},"distance":"dist.l2"}]
        self.assertEqual(ViewExtractor(None,view).extract(a.ravel())[0].shape,(7,))
