import unittest
import numpy as np
from src.calibration import fit_mapping
from src.evaluation import clustering
from src.paired_report import paired_difference
from src.resource_metrics import resource_snapshot

class Dummy:
    components=[0,1]
    def predict(self,x,allow_new=False):return {"id":int(x),"probabilities":{"0":.75 if x==0 else .25,"1":.25 if x==0 else .75}}

class ExtendedMetrics(unittest.TestCase):
    def test_soft(self):
        m=fit_mapping(Dummy(),[0,1],[5,6],soft=True)
        self.assertAlmostEqual(m["mapping"]["0"]["5"],.75)
        self.assertAlmostEqual(m["support"]["0"],1)
    def test_b_cubed(self):
        m=clustering(Dummy(),[0,0,1,1],[0,0,1,1])
        self.assertAlmostEqual(m["b_cubed_f1"],1)
        self.assertAlmostEqual(m["probe_effective_components"],2)
    def test_paired(self):
        r=paired_difference([.6,.7,.8],[.5,.5,.5])
        self.assertAlmostEqual(r["mean"],.2)
        self.assertEqual(r["pairs"],3)
        self.assertIn("process_peak_rss_bytes",resource_snapshot())
