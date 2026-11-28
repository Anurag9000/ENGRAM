import unittest
import importlib.util
import numpy as np
from src import graph_transport as g

class GraphTopology(unittest.TestCase):
    def test_graph(self):
        a=g.knn_graph([[0],[1],[2]],k=1)
        np.testing.assert_equal(a,a.T)
        self.assertAlmostEqual(g.netlsd(a,a),0)
        self.assertAlmostEqual(g.deltacon(a,a),0)
        self.assertEqual(g.wl_distance(a,a),0)
        self.assertGreater(g.wl_distance(a,np.zeros_like(a)),0)
    def test_topology(self):
        d=[[0,1],[.5,1.5]]
        np.testing.assert_equal(g.betti(d,[0,.5,1,1.5]),[1,2,1,0])
        self.assertAlmostEqual(g.persistence_entropy(d),np.log(2))
        np.testing.assert_allclose(g.persistence_landscape([[0,2]],[0,1,2],2),[0,1,0,0,0,0])
        self.assertEqual(g.persistence_image(d,[0,.5],[.5,1]).shape,(4,))
    @unittest.skipUnless(importlib.util.find_spec("ot"),"POT optional")
    def test_sinkhorn(self):
        a=np.array([[0.],[1.]])
        self.assertAlmostEqual(g.sinkhorn(a,a,reg=.5),0)
        self.assertGreater(g.sinkhorn(a,a+2,reg=.5),0)
