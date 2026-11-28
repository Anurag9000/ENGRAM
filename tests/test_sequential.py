import unittest
import numpy as np
from src.sequential import BOCPD,WindowEvidence,GaussianLR,calibrate_max,first_alarm
from src.views import ViewExtractor

class Sequential(unittest.TestCase):
    def test_posterior(self):
        m=BOCPD(max_run=10)
        for x in range(30):
            p=m.update(x)
            self.assertTrue(0<=p<=1+1e-12)
            self.assertAlmostEqual(np.exp(m.logp).sum(),1)
            self.assertLessEqual(len(m.logp),11)
    def test_windows(self):
        m=WindowEvidence(window=3)
        for x in [0,0,0,1,1]:self.assertIsNone(m.update(x))
        self.assertEqual(m.update(1),1)
    def test_calibration(self):
        spec={"id":"mosum","window":2}
        threshold=calibrate_max(spec,[np.zeros(8)]*20,.05)
        self.assertEqual(threshold,0)
        self.assertEqual(first_alarm(spec,[0,0,1,1],threshold),3)
    def test_paired_view(self):
        src={"source":"window"}
        v=[{"id":"cca","expression":{"op":"interaction.cca","inputs":[src,src]},"distance":"dist.l2"}]
        ext=ViewExtractor(None,v,model_kind="window")
        z=ext.extract(np.array([[0,1],[1,3],[2,1],[3,4]],float))[0]
        self.assertGreater(z.min(),.99)
