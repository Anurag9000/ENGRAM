import unittest
import numpy as np
from scipy.special import logsumexp
from src.slice_temporal import log_dirichlet,beam_ffbs,slice_temporal
from src.clustering import offline
from src.registry import resolve

class SliceTemporalTests(unittest.TestCase):
    def test_log_dirichlet_small_shapes(self):
        q=log_dirichlet([.0001,1.,2.],np.random.default_rng(1))
        self.assertTrue(np.isfinite(q).all());self.assertAlmostEqual(logsumexp(q),0.)
    def test_slice_feasibility(self):
        L=np.zeros((4,2));T=np.log([[.9,.1],[.2,.8]]);b=np.log([.95,.05]);u=np.log([.2,.3,.3,.3])
        z,r=beam_ffbs(L,T,b,u,np.random.default_rng(1))
        np.testing.assert_array_equal(z,[0,0,0,0]);self.assertIsNone(r)
    def test_hsmm_countdown(self):
        L=np.zeros((5,2));T=np.array([[-np.inf,0.],[0.,-np.inf]])
        b=np.log([.9,.1]);u=np.log([.5]*5)
        dur=np.array([[-np.inf,0.],[-np.inf,0.]])
        z,r=beam_ffbs(L,T,b,u,np.random.default_rng(2),dur)
        np.testing.assert_array_equal(z,[0,0,1,1,0]);np.testing.assert_array_equal(r,[1,0,1,0,1])
    def test_retrospective_models(self):
        x=np.r_[np.zeros((5,2)),np.ones((5,2))*3,np.zeros((5,2))]
        for sticky,D in ((0.,None),(4.,None),(0.,3)):
            with self.subTest(sticky=sticky,D=D):
                q=slice_temporal(x,sticky=sticky,duration_max=D,sweeps=2,seed=42,
                                 alpha=8.,gamma=.3,max_states=128)
                self.assertEqual(len(q["labels"]),len(x))
                self.assertTrue(np.all(q["labels"]>=0))
                self.assertTrue(np.isfinite(q["means"]).all())
                for event in q["trace"]:
                    self.assertLess(event["log_residual_bound"],event["minimum_log_slice"])
                if D:
                    for t in range(1,len(x)):
                        if q["remaining"][t-1]>1:
                            self.assertEqual(q["labels"][t],q["labels"][t-1])
                            self.assertEqual(q["remaining"][t],q["remaining"][t-1]-1)
                        else:self.assertNotEqual(q["labels"][t],q["labels"][t-1])
    def test_offline_dispatch(self):
        x=np.r_[np.zeros((3,2)),np.ones((3,2))]
        for name in ("hdp_hmm","sticky_hdp_hmm","infinite_hsmm"):
            params=dict(sweeps=1,alpha=8.,gamma=.3,seed=2)
            if name=="infinite_hsmm":params["duration_max"]=3
            self.assertEqual(len(offline(name,x,**params)),6)
            self.assertEqual(resolve("cluster."+name).mode,"offline")
