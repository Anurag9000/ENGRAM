import unittest
import numpy as np
from src.sequential_extra import GaussianGLR,GaussianMeanE,MultivariateEWMA,DirectionalMCUSUM,BoundedWindowScan
from src.sequential import calibrate_max,first_alarm

class ExtraSequential(unittest.TestCase):
    def test_glr(self):
        m=GaussianGLR(window=4,min_support=2)
        self.assertIsNone(m.update(1))
        self.assertAlmostEqual(m.update(1),1)
    def test_e(self):
        m=GaussianMeanE()
        self.assertAlmostEqual(m.update(0),-.5*np.log(2))
        self.assertAlmostEqual(m.threshold(.05),-np.log(.05))
    def test_vector(self):
        m=MultivariateEWMA(rate=.2,mean=(0.,0.),covariance=((1.,0.),(0.,1.)))
        self.assertAlmostEqual(m.update([1,2]),5)
        c=DirectionalMCUSUM()
        self.assertAlmostEqual(c.update(1),.5)
    def test_bounded(self):
        m=BoundedWindowScan(max_window=4,min_window=2)
        for v in [0,0,1]:self.assertIsNone(m.update(v))
        self.assertAlmostEqual(m.update(1),1)
    def test_calibration(self):
        spec={"id":"glr","window":4,"min_support":2}
        self.assertEqual(calibrate_max(spec,[np.zeros(8)]*20,.05),0)
        self.assertEqual(first_alarm(spec,[0,0,1,1],0),2)
