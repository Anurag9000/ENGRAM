import unittest,tempfile
from copy import deepcopy
from src.experiments import DEFAULT
from src.regimes import run_regime

class Regimes(unittest.TestCase):
    def test_regime(self):
        with tempfile.TemporaryDirectory() as root:
            base=deepcopy(DEFAULT);base["output"]=root
            base["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10)
            spec={"base_config":base,"window":{"length":5,"stride":3},
                "window_views":[{"id":"m","expression":{"source":"window"},"distance":"dist.mmd2"}],
                "cluster":{"mode":"view_medoid","exemplars":2,"max_state_bytes":1000000}}
            p,out=run_regime(spec)
            self.assertEqual(out["windows"],12)
            self.assertIsNone(out["semantic_accuracy"])
