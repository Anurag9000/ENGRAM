import json,subprocess,sys,unittest
class CLI(unittest.TestCase):
    def test_coverage(self):
        r=subprocess.run([sys.executable,"run.py","coverage"],capture_output=True,text=True,check=True)
        self.assertGreater(json.loads(r.stdout)["total_identifiers"],0)
    def test_planned(self):
        r=subprocess.run([sys.executable,"run.py","list","--status","planned"],capture_output=True,text=True,check=True)
        self.assertTrue(all(v["status"]=="planned" for v in json.loads(r.stdout)))
