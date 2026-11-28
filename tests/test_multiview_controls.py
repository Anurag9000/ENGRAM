import unittest
import numpy as np
from src.multiview_controls import ALGORITHMS,coassociation,multiple_kernel
from src.fusion_rules import pareto_front
from src.view_engrams import ViewEngram
class MultiView(unittest.TestCase):
    def test_controls(self):
        rng=np.random.default_rng(2);x=np.r_[rng.normal(0,.03,(8,2)),rng.normal(3,.03,(8,2))]
        a=[x,x[:,:1]*2]
        for name,fn in ALGORITHMS.items():
            kw={"iterations":2} if name=="coregularized_spectral" else {}
            self.assertEqual(fn(a,k=2,**kw).shape,(16,))
        self.assertGreater(np.linalg.eigvalsh(multiple_kernel(a)).min(),-1e-9)
        np.testing.assert_allclose(coassociation([[0,0,1],[4,4,2]]),[[1,1,0],[1,1,0],[0,0,1]])
    def test_pareto(self):
        np.testing.assert_equal(pareto_front([[1,2],[2,1],[3,3]],[1,1]),[True,True,False])
        views=[{"id":"a","distance":"dist.l2","expression":{"source":"embedding"}},{"id":"b","distance":"dist.l2","expression":{"source":"embedding"}}]
        m=ViewEngram(views,fusion_mode="pareto",penalty=.3)
        m.observe((np.array([0.]),np.array([0.])))
        self.assertTrue(m.predict((np.array([2.]),np.array([2.])))["new"])
        self.assertEqual(m.predict((np.array([0.]),np.array([0.])))["id"],0)
