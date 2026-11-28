import tempfile,unittest,json,copy
from pathlib import Path
from src.experiments import DEFAULT
from src.campaign import plan,execute

class CampaignTests(unittest.TestCase):
    def test_plan_and_execute(self):
        with tempfile.TemporaryDirectory() as d:
            c=copy.deepcopy(DEFAULT);c["data"].update(n=30,stream_n=20,development_n=5,calibration_n=5)
            spec={"max_attempts":5,"stages":[{"name":"a","base":c,"axes":{"cluster.penalty":[.4,.4,-1.,.8]}},
                   {"name":"b","base":c,"axes":{"seed":[43,44,45]}}]}
            s=plan(spec,d);self.assertEqual(s["nominal"],7);self.assertEqual(s["scanned"],5)
            self.assertEqual(s["unscanned"],2);self.assertEqual(s["counts"],{"queued":3,"deduplicated":1,"rejected":1})
            r=execute(d,max_jobs=1);self.assertEqual(r["counts"]["completed"],1)
            ledger=json.loads((Path(d)/"ledger.json").read_text());row=ledger["jobs"][0]
            self.assertEqual(row["status"],"completed");self.assertTrue((Path(row["attempts"][0]["path"])/"stdout.log").exists())
            r=execute(d,max_jobs=1);self.assertEqual(r["counts"]["completed"],2)
