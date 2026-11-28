import copy,json,random,tempfile,unittest
from pathlib import Path
import numpy as np
from src.experiments import DEFAULT,run
from src.provenance import capture_rng,restore_rng
from src.research_report import detailed_report
from src.utils import atomic_json

class ProvenanceReport(unittest.TestCase):
    def test_rng_roundtrip(self):
        random.seed(23);np.random.seed(23)
        s=json.loads(json.dumps(capture_rng()))
        expected=(random.random(),np.random.random())
        restore_rng(s);self.assertEqual(expected,(random.random(),np.random.random()))
    def test_resume_integrity_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=copy.deepcopy(DEFAULT);cfg["output"]=tmp+"/runs"
            cfg["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10)
            cfg["stream"]["checkpoint_every"]=10
            cfg["eval"].update(checkpoint_probes=True,extended_metrics=True)
            root,_=run(cfg,stop_after=20)
            run(cfg,resume=root)
            ck=json.loads((root/"checkpoint.json").read_text());self.assertIn("rng",ck)
            r=detailed_report(tmp+"/runs",tmp+"/report")
            self.assertEqual(r["runs"],1);self.assertFalse(r["rejected"])
            for name in ("runs.csv","events.csv","components.png","retention_fixed.png","aggregate.csv"):
                self.assertTrue((Path(tmp)/"report"/name).exists(),name)
            p=root/"manifest.json";m=json.loads(p.read_text());m["code_hash"]="changed";atomic_json(p,m)
            with self.assertRaisesRegex(ValueError,"code_hash"):run(cfg,resume=root)
