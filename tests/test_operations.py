import unittest,tempfile
from copy import deepcopy
from src.experiments import DEFAULT,run
from src.operations import calibrate,evaluate,extract_cache

class Operations(unittest.TestCase):
    def test_frozen_evaluation_and_cache(self):
        with tempfile.TemporaryDirectory() as root:
            cfg=deepcopy(DEFAULT)
            cfg["output"]=root
            cfg["cache"]={"enabled":True,"root":root+"/cache"}
            cfg["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10)
            self.assertEqual(extract_cache(cfg)["samples"],40)
            p,r=run(cfg)
            calibrate(p)
            out=evaluate(p)
            self.assertEqual(out["semantic"],r["development"]["semantic"])
