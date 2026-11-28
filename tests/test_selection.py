import unittest,tempfile
from copy import deepcopy
import numpy as np
from src.engrams import Engram
from src.selection import reconstruction_score,nondominated,rank_runs
from src.experiments import DEFAULT,run

class Selection(unittest.TestCase):
    def test_score(self):
        m=Engram(penalty=.1)
        for z in [[0,0],[2,2]]:m.observe(z)
        x=[[0,0],[2,2]]
        score=reconstruction_score(m,x,x,x,x)
        self.assertEqual(score["mse"],0)
        self.assertEqual(score["relative_mse"],0)
        self.assertEqual(score["coverage"],1)
    def test_pareto(self):
        rows=[{"x":1,"y":2},{"x":2,"y":1},{"x":3,"y":3}]
        self.assertEqual(nondominated(rows,["x","y"]),rows[:2])
    def test_runner(self):
        with tempfile.TemporaryDirectory() as path:
            cfg=deepcopy(DEFAULT);cfg["output"]=path;cfg["eval"]["label_free_selection"]=True
            cfg["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10)
            _,s=run(cfg)
            self.assertIn("label_free_selection",s)
            self.assertEqual(rank_runs(path)[0]["runs"],1)
