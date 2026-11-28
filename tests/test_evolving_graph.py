import json,unittest
import numpy as np
from scipy.spatial.distance import cdist
from src.evolving_graph import RollingDistances,EvolvingGraph
from src.stream_optics import StreamingOPTICS,optics_order,epsilon_partition
from src.experiments import make_learner,validate,restore_learner
from src.utils import fingerprint

class EvolvingGraphTests(unittest.TestCase):
    def test_incremental_distances(self):
        g=RollingDistances(4)
        for i in range(10):
            g.insert([i,i*i],i)
            np.testing.assert_allclose(g.D,cdist(g.x,g.x))
            self.assertLessEqual(len(g.ids),4)
    def test_community_moves(self):
        m=EvolvingGraph(window_size=8,radius=.4,sigma=.2)
        for x in [[0.,0.],[.1,0.],[0.,.1],[3.,3.],[3.1,3.],[3.,3.1]]:
            e=m.observe(x);self.assertGreaterEqual(e["modularity_after"]+1e-9,e["modularity_before"])
        self.assertEqual(len(m.components),2)
        self.assertNotEqual(m.predict([0.,0.],False)["id"],m.predict([3.,3.],False)["id"])
    def test_optics_incremental_core_and_order(self):
        m=StreamingOPTICS(window_size=6,min_samples=2,max_eps=1.,cluster_eps=.3)
        for x in [[0.],[.1],[.2],[3.],[3.1],[3.2],[.15],[.25]]:
            m.observe(x)
            for i,j in enumerate(m.graph.ids):
                v=np.sort(m.graph.D[i])[1] if len(m.graph.ids)>1 else np.inf
                expected=float(v) if v<=1. else None
                self.assertEqual(m.core[j],expected)
            self.assertEqual(set(m.order),set(m.graph.ids))
        self.assertEqual(len(m.components),2)
    def test_spectral_basis(self):
        m=EvolvingGraph(mode="spectral_online",window_size=8,k=2,maintenance=1)
        for i in range(12):
            e=m.observe([float(i%2)*3,.01*i])
            self.assertTrue(np.isfinite(e["spectral_residual"]))
            np.testing.assert_allclose(m.basis.T@m.basis,np.eye(m.basis.shape[1]),atol=1e-8)
            self.assertEqual(m.basis_ids,m.graph.ids)
        self.assertEqual(len(m.components),2)
    def test_dispatch_and_resume(self):
        for mode in ("incremental_community","spectral_online","optics_stream"):
            with open("configs/"+mode+".json") as f:cfg=json.load(f)
            m=make_learner(validate(cfg));data=np.random.default_rng(42).normal(size=(24,cfg["data"]["d"]))
            for x in data[:12]:
                before=fingerprint(m.snapshot());p=m.predict(x)
                self.assertEqual(before,fingerprint(m.snapshot()));m.observe(x,p)
            r=restore_learner(json.loads(json.dumps(m.snapshot())))
            for x in data[12:]:self.assertEqual(m.observe(x),r.observe(x))
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
