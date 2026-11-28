import unittest
import itertools
import numpy as np
from src.vine_statistics import *
class VineStatistics(unittest.TestCase):
    def test_density(self):
        u=np.array([[.2,.3,.4],[.8,.6,.7]])
        model={"dimension":3,"order":[0,1,2],"levels":[[{"family":"independence","theta":0},{"family":"independence","theta":0}],[{"family":"independence","theta":0}]]}
        np.testing.assert_equal(cvine_log_density(u,model),[0,0])
        x=np.random.default_rng(1).normal(size=(100,3));x[:,1]+=.6*x[:,0]
        for f in ("gaussian","clayton","auto"):
            m=fit_cvine(x,family=f)
            self.assertTrue(np.isfinite(cvine_log_density(u,m)).all())
    def test_mdl(self):
        self.assertAlmostEqual(sum(np.exp(-mdl(x,2)) for x in itertools.product(range(2),repeat=4)),1)
        self.assertAlmostEqual(mdl([0,0,0],1),0)
    def test_innovation(self):
        z=state_space_innovation([[2.]],F=[[1]],H=[[1]],Q=[[0]],R=[[1]],mean=[0],covariance=[[1]])
        np.testing.assert_allclose(z,[[np.sqrt(2)]])
