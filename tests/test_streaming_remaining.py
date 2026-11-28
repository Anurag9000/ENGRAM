import json,unittest
import numpy as np
from src.d_stream import DStream
from src.streamkmpp import StreamKMPlusPlus,weighted_tree_summary
from src.online_hierarchy import OnlineHierarchy
from src.experiments import make_learner,restore_learner,validate
from src.utils import fingerprint

class StreamingRemaining(unittest.TestCase):
    def test_d_stream_density_and_pruning(self):
        m=DStream(lower=[0.],upper=[4.],bins=4,decay_factor=.8,Cm=2.,Cl=.5,maintenance=1)
        for _ in range(8):m.observe([.2])
        self.assertEqual(len(m.components),1)
        for _ in range(30):m.observe([3.1])
        self.assertNotIn((0,),m.cells)
        self.assertEqual(len(m.components),1)
        self.assertEqual(m.observe([5.])["kind"],"outside_domain")
        self.assertAlmostEqual(m.sporadic_threshold(1,3),m.sparse*(1-.8**3))
    def test_weighted_coreset(self):
        x=np.arange(12,dtype=float).reshape(6,2);w=np.arange(1,7,dtype=float)
        leaves=weighted_tree_summary(x,w,np.arange(6),3,np.random.default_rng(42))
        self.assertEqual(len(leaves),3)
        self.assertAlmostEqual(sum(w[q.rows].sum() for q in leaves),w.sum())
        self.assertEqual(sorted(np.concatenate([q.rows for q in leaves]).tolist()),list(range(6)))
        for q in leaves:self.assertIn(q.representative,q.rows)
        m=StreamKMPlusPlus(capacity=4,k=2,max_levels=8,maintenance=2)
        for v in np.tile(x,(3,1)):m.observe(v)
        self.assertAlmostEqual(sum(b.weights.sum() for b in m.levels.values()),18)
        self.assertEqual(len(m.components),2)
    def test_hierarchy_exact_stats(self):
        m=OnlineHierarchy(radius=.25)
        x=np.array([[0.,0.],[0.,.1],[5.,5.],[5.,5.1],[2.,2.]])
        for v in x:m.observe(v)
        np.testing.assert_allclose(m.root.mean,x.mean(0))
        self.assertAlmostEqual(m.root.scatter,float(np.sum((x-x.mean(0))**2)))
        self.assertEqual(m.root.n,len(x));self.assertEqual(len(m.components),3)
        self.assertEqual(len(m.cut(100)),1)
    def test_dispatch_and_resume(self):
        for mode in ("d_stream","streamkmpp","online_hierarchy"):
            with open("configs/"+mode+".json") as f:cfg=json.load(f)
            m=make_learner(validate(cfg))
            data=np.random.default_rng(42).normal(size=(20,cfg["data"]["d"]))
            for v in data[:10]:
                before=fingerprint(m.snapshot());p=m.predict(v)
                self.assertEqual(before,fingerprint(m.snapshot()));m.observe(v,p)
            r=restore_learner(json.loads(json.dumps(m.snapshot())))
            for v in data[10:]:self.assertEqual(m.observe(v),r.observe(v))
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
