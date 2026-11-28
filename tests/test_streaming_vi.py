import json,unittest
import numpy as np
from src.streaming_vi import StreamingVI
from src.experiments import validate,make_learner,restore_learner
from src.registry import resolve
from src.utils import fingerprint

class StreamingVITests(unittest.TestCase):
    def test_objective_and_mass(self):
        for mode in StreamingVI.MODES:
            m=StreamingVI(mode=mode,alpha=2,tail_mass_threshold=.4,max_iterations=40)
            data=np.array([[0.,0.],[.1,.2],[3.,3.],[3.1,3.],[0.,0.],[6.,6.]])
            for x in data:
                before=fingerprint(m.snapshot());p=m.predict(x)
                self.assertEqual(before,fingerprint(m.snapshot()))
                e=m.observe(x,p);trace=e["elbo_trace"]
                self.assertTrue(np.isfinite(trace).all())
                self.assertTrue(np.all(np.diff(trace)>=-1e-6))
                self.assertAlmostEqual(sum(c.mass for c in m.factors),m.time)
            self.assertGreater(len(m.components),0)
            if m.adaptive:self.assertGreater(len(m.factors),1)
            r=restore_learner(json.loads(json.dumps(m.snapshot())))
            for x in data:self.assertEqual(m.observe(x),r.observe(x))
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_zero_kl_and_batch_coordinates(self):
        m=StreamingVI(truncation=3);q=m._initial(2)
        self.assertAlmostEqual(m._kl(q,q),0.)
        factors,r,trace,_=m.coordinate_update(np.array([[0.,1.],[2.,3.]]),q)
        np.testing.assert_allclose(r.sum(1),1.)
        self.assertAlmostEqual(sum(c.mass for c in factors),2.)
        self.assertTrue(np.all(np.diff(trace)>=-1e-6))
    def test_adaptive_cap_retains_tail_mass(self):
        m=StreamingVI(mode="truncation_free_variational",max_components=1,alpha=20,tail_mass_threshold=.01)
        m.observe([0.,0.]);self.assertEqual(len(m.factors),2)
        for x in ([100.,100.],[100.,100.]):m.observe(x)
        self.assertEqual(len(m.factors),2)
        self.assertAlmostEqual(sum(c.mass for c in m.factors),3.)
        self.assertTrue(m.nbytes()<=m.params["max_state_bytes"])
    def test_registry_and_configs(self):
        for mode in StreamingVI.MODES:
            with open("configs/"+mode+".json") as f:cfg=json.load(f)
            self.assertEqual(make_learner(validate(cfg)).params["mode"],mode)
            self.assertEqual(resolve("inference."+mode).mode,"online")
