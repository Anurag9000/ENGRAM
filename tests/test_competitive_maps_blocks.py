import unittest
import numpy as np
from src.competitive_maps import CompetitiveMap
from src.clustering import offline
from src.graph_blocks import collapsed_score,dc_score
from src.utils import fingerprint
class MapsBlocks(unittest.TestCase):
    def test_map(self):
        for mode in CompetitiveMap.MODES:
            m=CompetitiveMap(mode=mode,growth_threshold=.1,k=2,rows=1,cols=2)
            for x in [[0,0],[1,1],[0,.1],[5,5],[6,6]]:
                h=fingerprint(m.snapshot());a=m.predict(x);self.assertEqual(h,fingerprint(m.snapshot()));m.observe(x,a)
            r=CompetitiveMap.restore(m.snapshot())
            self.assertEqual(m.observe([1,2]),r.observe([1,2]))
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
    def test_blocks(self):
        a=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0.]])
        z=np.array([0,0,1,1]);self.assertAlmostEqual(collapsed_score(a,z),collapsed_score(a,1-z))
        self.assertAlmostEqual(dc_score(a,z),dc_score(a,1-z))
        rng=np.random.default_rng(5);x=np.r_[rng.normal(1,.02,(8,2)),rng.normal(3,.02,(8,2))]
        for name in ("stochastic_block","degree_corrected_block","nonparametric_block","bregman_clustering"):
            kw={"sweeps":2,"neighbors":3} if name=="nonparametric_block" else {"k":2,"iterations":3,**({"neighbors":3} if name!="bregman_clustering" else {})}
            self.assertEqual(offline(name,x,**kw).shape,(16,))
