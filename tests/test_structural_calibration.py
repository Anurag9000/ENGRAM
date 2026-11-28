import unittest,copy,tempfile
import numpy as np
from src.structural_calibration import upper_binomial,paths,path_events,calibrate_structure
from src.experiments import DEFAULT

class StructuralCalibration(unittest.TestCase):
    def test_upper(self):
        self.assertAlmostEqual(upper_binomial(0,100,.05),1-.05**.01)
        self.assertEqual(upper_binomial(5,5,.05),1)
    def test_path(self):
        a=copy.deepcopy(DEFAULT);a["cluster"]["penalty"]=1.
        x=next(paths(1,16,8,42,scale=.01))
        self.assertIsNone(path_events(a,x,4)["first"]["birth"])
        x[8:,0]+=4
        self.assertEqual(path_events(a,x,4)["first"]["birth"],8)
    def test_benchmark(self):
        a=copy.deepcopy(DEFAULT)
        with tempfile.TemporaryDirectory() as out:
            s={"base_config":a,"axes":{"cluster.penalty":[.5,1.]},"trials":2,
               "horizon":16,"warmup":4,"change_at":8,"calibration_paths":10,
               "evaluation_paths":5,"alpha":.9,"scale":.01,"output":out}
            self.assertTrue(calibrate_structure(s,True)["calibration_can_certify_zero_alarms"])
            r=calibrate_structure(s)
            self.assertIsNotNone(r["selected_index"])
            self.assertIn("gaussian",r["evaluation"])
