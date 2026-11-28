import unittest,copy
from src.scheduling import brackets,hyperband,parallel
from src.experiments import DEFAULT

class SchedulerTests(unittest.TestCase):
    def test_brackets(self):
        a=brackets(3,3)
        self.assertEqual(a[0]["counts"],[9,3,1])
        self.assertEqual(a[0]["rungs"],[0,1,2])
        self.assertEqual(a[-1]["counts"],[3])
        self.assertEqual(a[-1]["rungs"],[2])
    def test_dry(self):
        a=copy.deepcopy(DEFAULT);b=copy.deepcopy(DEFAULT)
        a["data"]["stream_n"]=100;b["data"]["stream_n"]=300
        out=hyperband({"rungs":[a,b],"axes":{"cluster.penalty":[.2,.5]},"max_trials":5},True)
        self.assertLessEqual(out["evaluations"],5)
        b["name"]="other"
        rows=parallel({"configs":[a,b],"slots":["cpu","cuda:1"]},True)
        self.assertEqual(rows["jobs"][1]["slot"],"cuda:1")
        with self.assertRaises(ValueError):parallel({"configs":[a,a],"slots":["cpu","cpu"]},True)
