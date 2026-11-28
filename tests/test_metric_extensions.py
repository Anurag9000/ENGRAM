import unittest
import numpy as np
from src import metric_extensions as m
from src.views import ViewExtractor

class Metrics(unittest.TestCase):
    def test_transport(self):
        a=[[0.],[1.]];b=[[10.],[11.]]
        self.assertAlmostEqual(m.bounded_lipschitz(a,a),0)
        self.assertAlmostEqual(m.bounded_lipschitz(a,b),2)
        self.assertAlmostEqual(m.max_sliced_wasserstein(a,b),10)
        self.assertAlmostEqual(m.levy([0],[.2]),.2,places=6)
        self.assertAlmostEqual(m.levy([0,0,1],[1,0,0]),0)
    def test_graph(self):
        a=np.ones((3,3))-np.eye(3);b=a.copy();b[0,1]=b[1,0]=0
        np.testing.assert_equal(m.graphlet_signature(a),[0,0,0,1])
        np.testing.assert_equal(m.graphlet_signature(b),[0,0,1,0])
        self.assertAlmostEqual(m.graph_heat(a,a),0)
        self.assertGreater(m.graph_heat(a,b),0)
        self.assertAlmostEqual(m.graphlet_kernel(a,b),0)
    def test_series(self):
        a=[0,1,0,1,0,1]
        self.assertAlmostEqual(m.acf_distance(a,a,2),0)
        self.assertGreater(m.transition_distance(a,[0,0,0,1,1,1],2),0)
        self.assertAlmostEqual(m.functional_lp([0,1],[0,.5,1]),0)
        v=[{"id":"acf","expression":{"op":"stat.acf_signature","input":{"op":"scalar_sample","input":{"source":"embedding"}},"params":{"lags":2}},"distance":"dist.l2"}]
        self.assertEqual(ViewExtractor(None,v).extract(a)[0].shape,(2,))

    def test_registry_backward_compatibility(self):
        from src.registry import resolve
        self.assertEqual(resolve("dist.transition_distance").inputs,("matrix","matrix"))
        self.assertEqual(resolve("dist.categorical_transition_distance").inputs,("sequence","sequence"))
        self.assertIs(resolve("dist.levy_bisection").function,m.levy)
