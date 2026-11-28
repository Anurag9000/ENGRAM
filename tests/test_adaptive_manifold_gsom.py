import unittest
import json
import numpy as np
from src.adaptive_density import AdaptiveDensity
from src.growing_som import GrowingSOM
from src.manifold_representation import manifold,geodesic_profile_distance
from src.experiments import make_learner,restore_learner,validate
from src.registry import resolve
from src.utils import fingerprint
from src.views import ViewExtractor
from src.view_engrams import ViewEngram

class RemainingAlgorithms(unittest.TestCase):
    def test_adaptive_density_discovery_and_resume(self):
        m=AdaptiveDensity(initial_radius=.5,min_radius=.1,decay=.0001,min_mass=2,maintenance=2)
        data=[[0.,0.],[.01,0.],[.02,0.],[5.,5.],[5.02,5.],[5.03,5.]]
        for x in data:
            before=fingerprint(m.snapshot());p=m.predict(x)
            self.assertEqual(before,fingerprint(m.snapshot()));m.observe(x,p)
        self.assertEqual(len(m.components),2)
        self.assertNotEqual(m.predict([0.,0.],False)["id"],m.predict([5.,5.],False)["id"])
        r=restore_learner(json.loads(json.dumps(m.snapshot())))
        for x in data:self.assertEqual(m.observe(x),r.observe(x))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
        self.assertLessEqual(m.nbytes(),m.params["max_state_bytes"])
    def test_density_cap(self):
        m=AdaptiveDensity(max_microclusters=1,min_radius=.1,initial_radius=.1,max_radius=.2)
        m.observe([0.,0.])
        self.assertEqual(m.observe([10.,10.])["kind"],"capacity_reject")
        self.assertEqual(m.rejected,1)
    def test_gsom_growth_and_smoothing(self):
        m=GrowingSOM(spread_factor=.99,growth_steps=6,max_components=12)
        for x in [[0.,0.],[0.,1.],[1.,0.],[1.,1.]]:m.observe(x)
        self.assertEqual(len(m.components),4)
        before=fingerprint(m.snapshot());p=m.predict([10.,10.])
        self.assertEqual(before,fingerprint(m.snapshot()))
        e=m.observe([10.,10.],p);self.assertTrue(e["inserted"])
        m.observe([10.,10.]);n=len(m.components)
        self.assertEqual(m.observe([100.,100.])["phase"],"smoothing")
        self.assertEqual(len(m.components),n)
        r=restore_learner(json.loads(json.dumps(m.snapshot())))
        self.assertEqual(m.observe([3.,2.]),r.observe([3.,2.]))
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_manifold_geometry_and_view(self):
        x=np.array([[0.,0.],[1.,0.],[2.,0.],[3.,0.]])
        a=manifold(x,k=1)
        self.assertAlmostEqual(a[0,3],3.)
        self.assertAlmostEqual(geodesic_profile_distance(a,manifold(x[::-1]+5,k=1)),0.)
        self.assertGreater(geodesic_profile_distance(a,manifold(2*x,k=1)),0.)
        with self.assertRaises(ValueError):manifold([[0.],[1.],[10.],[11.]],k=1)
        views=[{"id":"geometry","expression":{"op":"repr.manifold","input":{"source":"window"},"params":{"k":1}},"distance":"dist.manifold_geodesic_profile"}]
        z=ViewExtractor(None,views,model_kind="window").extract(x)
        m=ViewEngram(views);m.observe(z)
        self.assertEqual(m.predict(z,False)["id"],0)
    def test_runner_dispatch_and_registry(self):
        for mode in ("adaptive_density","growing_som"):
            with open("configs/"+mode+".json") as f:cfg=json.load(f)
            m=make_learner(validate(cfg));self.assertEqual(m.params["mode"],mode)
            self.assertEqual(resolve("cluster."+mode).mode,"online")
        self.assertEqual(resolve("repr.manifold").output,"manifold")
