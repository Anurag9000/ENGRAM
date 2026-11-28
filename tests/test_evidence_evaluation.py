import unittest,copy,tempfile
import numpy as np
from src import evidence_tests as e
from src.evaluation import intrinsic
from src.experiments import DEFAULT,run
class EvidenceEvaluation(unittest.TestCase):
    def test_tests(self):
        self.assertAlmostEqual(e.sign_test([1,2,3,4])["pvalue"],.125)
        self.assertAlmostEqual(e.variance_ratio([1,2,3],[2,3,4])["pvalue"],1)
        self.assertAlmostEqual(e.z_mean([-1,1])["pvalue"],1)
        self.assertAlmostEqual(e.contingency([[10,10],[10,10]])["pvalue"],1)
        self.assertTrue(e.equivalence_welch([0.,.01,-.01],[0.,-.01,.01],.1)["equivalent"])
        np.testing.assert_equal(e.bonferroni([.1,.8]),[.2,1])
        self.assertEqual(e.information_criteria(-10,2,100)["aic"],24)
    def test_intrinsic(self):
        x=np.array([[0.,0],[0,.1],[3,3],[3,3.1]])
        r=intrinsic(x,[0,0,1,1])
        self.assertGreater(r["silhouette"],.9)
        self.assertGreater(r["dunn"],20)
    def test_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=copy.deepcopy(DEFAULT);c["output"]=tmp;c["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10)
            c["eval"]["extended_metrics"]=True
            root,r=run(c)
            self.assertIn("intrinsic",r["development"])
            self.assertIn("selective_curve",r["development"]["calibration_diagnostics"])
