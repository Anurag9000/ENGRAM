import unittest,importlib.util
import numpy as np
from src import neural_discrepancies as n
from src.temporal_models import PredictableBettingE
class NeuralDiscrepancies(unittest.TestCase):
    def test_fixed(self):
        x=np.arange(12.).reshape(6,2)
        layers=[{"weight":np.eye(2).tolist(),"bias":[0,0],"activation":"identity"}]
        self.assertAlmostEqual(n.deep_mmd(x,x,layers),0)
        self.assertGreater(n.deep_mmd(x,x+20,layers),0)
        R=np.array([[0.,1.],[-1.,0.]])
        x=np.random.default_rng(2).normal(size=(20,2))
        self.assertAlmostEqual(n.cross_model_alignment(x,x@R+3),0,places=10)
        np.testing.assert_equal(n.hypergraph_interaction([[1,0],[0,1]],[[0,1],[1,0]]),[0,.5,.5,0])
    def test_betting(self):
        e=PredictableBettingE()
        self.assertEqual(e.update(1),0.)
        for _ in range(100):s=e.update(1)
        self.assertGreater(s,10)
        # One-step average capital under fair Bernoulli is exactly one.
        import copy
        a=copy.deepcopy(e);b=copy.deepcopy(e);old=np.exp(s)
        self.assertAlmostEqual((np.exp(a.update(0))+np.exp(b.update(1)))/2/old,1)
    @unittest.skipUnless(importlib.util.find_spec("torch"),"Optional torch")
    def test_critic(self):
        x=np.random.default_rng(4).normal(size=(20,2))
        self.assertEqual(n.neural_ipm(x,x,steps=5),0)
        a=n.neural_ipm(x,x+5,steps=20)
        self.assertGreater(a,0);self.assertLessEqual(a,2)
        self.assertAlmostEqual(a,n.neural_ipm(x+5,x,steps=20))
        import torch
        torch.testing.assert_close(n.virtual_intervention(lambda x:x*x,torch.tensor([2.]),torch.tensor([1.])),torch.tensor([5.]))
