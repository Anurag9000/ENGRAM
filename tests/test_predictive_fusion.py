import unittest,json
import numpy as np
from scipy.special import logsumexp
from src.bayesian_views import BayesianViews
from src.predictive_fusion import predictive
from src.statistics import Moments
from src.experiments import validate,make_learner,restore_learner
from src.utils import fingerprint

class PredictiveFusion(unittest.TestCase):
    def test_identity_copula(self):
        p=[dict(m0=0.,kappa0=1.,a0=2.,b0=.1)]*2
        x=([.2],[.5]);s=[Moments.empty(1),Moments.empty(1)]
        self.assertAlmostEqual(predictive(x,s,p),predictive(x,s,p,np.eye(2)))
    def test_causal_model_weights(self):
        with open("configs/bayesian_predictive_fusion.json") as f:cfg=json.load(f)
        m=make_learner(validate(cfg));x=(np.array([.2]),np.array([.5]))
        before=fingerprint(m.snapshot());p=m.predict(x)
        self.assertEqual(before,fingerprint(m.snapshot()))
        ll=m._model_logliks(x,[Moments.empty(1),Moments.empty(1)])
        expected=m.initial_weights+ll;expected-=logsumexp(expected)
        m.observe(x,p);np.testing.assert_allclose(m.components[0].log_model_weights,expected)
        r=restore_learner(json.loads(json.dumps(m.snapshot())))
        for y in (x,(np.array([.3]),np.array([.7]))):
            self.assertEqual(m.predict(y),r.predict(y))
            self.assertEqual(m.observe(y),r.observe(y))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        a=m.predict(x,False);self.assertAlmostEqual(sum(a["probabilities"].values()),1.)
