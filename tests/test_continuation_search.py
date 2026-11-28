import unittest,tempfile,copy,json
from pathlib import Path
from src.experiments import DEFAULT,run
from src.operations import frozen_run
from src.continuation_search import successive_halving
from src.utils import fingerprint

class Continuation(unittest.TestCase):
    def test_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=copy.deepcopy(DEFAULT);c["output"]=tmp;c["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10)
            c["name"]="prefix";p,s=run(c,stop_after=13)
            self.assertEqual(s["cursor"],13);self.assertNotIn("development",s)
            self.assertFalse((p/"calibration"/"mapping.json").exists())
            with self.assertRaises(ValueError):frozen_run(p)
            _,res=run(c,resume=p,stop_after=40)
            c["name"]="full";q,full=run(c)
            a=json.loads((p/"checkpoint.json").read_text());b=json.loads((q/"checkpoint.json").read_text())
            self.assertEqual(fingerprint(a["learner"]),fingerprint(b["learner"]))
            self.assertEqual(res["development"],full["development"])
    def test_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=copy.deepcopy(DEFAULT);c["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10)
            s={"base_config":c,"axes":{"cluster.penalty":[.2,.4,.8,1.2]},"trials":4,"budgets":[10,20,40],"eta":2,"output":tmp,"max_updates":100}
            a=successive_halving(s);self.assertIsNotNone(a["best"]);self.assertLessEqual(a["planned_update_charges"],100)
            b=successive_halving(s);self.assertEqual(a["best"],b["best"])
            for row in a["history"][0]["rows"]:
                self.assertIn("objective",row)
