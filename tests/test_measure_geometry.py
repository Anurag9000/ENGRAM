import unittest
import numpy as np
from src import measure_geometry as m
class MeasureGeometry(unittest.TestCase):
    def test_csi(self):
        self.assertAlmostEqual(m.csi([.2,.8],[.8,.2]),.6*np.log(16))
    def test_graph(self):
        x=np.arange(5.)[:,None]
        self.assertAlmostEqual(m.geodesic(x,0,4,neighbors=1),4)
        self.assertGreater(m.diffusion_distance(x,0,4),0)
        self.assertAlmostEqual(m.diffusion_distance(x,1,1),0)
    def test_cross(self):
        t=np.arange(64.);x=np.c_[np.sin(t),np.cos(t)]
        self.assertAlmostEqual(m.cross_spectral_distance(x,x),0)
        self.assertGreater(m.cross_spectral_distance(x,x*np.array([1,-1])),0)
    def test_barycenter(self):
        r=m.wasserstein_barycenter([[[0.]],[[2.]]],support=[[0.],[1.],[2.]])
        np.testing.assert_allclose(r["mass"],[0,1,0],atol=1e-9)
        self.assertAlmostEqual(r["squared_cost"],1)
    def test_wfr(self):
        self.assertAlmostEqual(m.wfr_static([[0]],[[0]],mass_a=[1],mass_b=[4]),1,places=5)
        self.assertAlmostEqual(m.wfr_static([[0]],[[10]]),np.sqrt(2))
        self.assertAlmostEqual(m.wfr_static([[0]],[[0]]),0,places=5)
        self.assertAlmostEqual(m.wfr_static([[0]],[[1]]),np.sqrt(2-2*np.cos(.5)),places=5)
