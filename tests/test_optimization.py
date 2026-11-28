import unittest
from src.optimization import discrete_space,choose_candidate,optimize
from src.experiments import DEFAULT

class Optimization(unittest.TestCase):
    def test_search(self):
        v,i,e=discrete_space({"a":[1,2,3],"b":[0,1]})
        self.assertEqual(len(v),6)
        h=[{"index":0,"objective":.5},{"index":1,"objective":.2}]
        for m in ("bayesian_optimization","evolutionary_search","beam_search"):
            j=choose_candidate(i,e,h,m,initial=2)
            self.assertIn(j,range(2,6))
            self.assertEqual(j,choose_candidate(i,e,h,m,initial=2))
    def test_dry(self):
        a=optimize({"base_config":DEFAULT,"axes":{"cluster.penalty":[.2,.4]},"trials":2},True)
        self.assertEqual(a["valid"],2)
        self.assertEqual(a["max_trials"],2)
