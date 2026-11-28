import unittest
import numpy as np
from src import information_geometry as g
from src.views import ViewExtractor
from src.more_distances import general_f

class InformationGeometry(unittest.TestCase):
    def test_xor(self):
        a=[0,0,1,1]*8;b=[0,1,0,1]*8;t=np.bitwise_xor(a,b)
        np.testing.assert_allclose(g.pid_imin(a,b,t),[0,0,0,np.log(2)],atol=1e-12)
        self.assertGreater(g.lancaster(a,b,t),0)
    def test_conditional(self):
        a=np.array([[0,0],[1,0],[2,1],[3,1]])
        self.assertAlmostEqual(g.conditional_mmd(a,a),0)
        b=a.copy();b[:,0]+=2
        self.assertGreater(g.conditional_mmd(a,b),0)
        self.assertAlmostEqual(g.gaussian_fisher(a,a),0)
        self.assertGreater(g.gaussian_ksd([[0.]]),0)
        self.assertAlmostEqual(general_f([.2,.8],[.2,.8],"hellinger"),0)
    def test_sequence(self):
        x=[0,1,2,3]
        self.assertAlmostEqual(g.soft_dtw(x,x),0)
        self.assertGreater(g.soft_dtw(x,[3,2,1,0]),0)
        self.assertAlmostEqual(g.derivative_dtw(x,[2,3,4,5]),0)
        self.assertEqual(g.recurrence_quantification(np.array(x)[:,None]).shape,(4,))
    def test_typed(self):
        src={"source":"window"}
        v=[{"id":"rqa","expression":{"op":"stat.recurrence_quantification","input":src},"distance":"dist.l2"}]
        self.assertEqual(ViewExtractor(None,v,model_kind="window").extract([[0,1],[1,2],[0,1]])[0].shape,(4,))
