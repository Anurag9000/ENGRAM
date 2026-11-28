import unittest
import numpy as np
from src.hdp_gibbs import fit_hdp
from src.clustering import offline

class HDPTests(unittest.TestCase):
    def test_franchise(self):
        x=np.random.default_rng(42).normal(size=(24,3))
        a=fit_hdp(x,group_size=6,sweeps=3)
        b=fit_hdp(x,group_size=6,sweeps=3)
        np.testing.assert_array_equal(a["labels"],b["labels"])
        self.assertEqual(set(a["table"]),set(a["table_dishes"]))
        for t in np.unique(a["table"]):
            self.assertEqual(len(set(a["groups"][a["table"]==t])),1)
        self.assertEqual(len(set(a["labels"])),a["trace"][-1]["dishes"])
        self.assertEqual(offline("hdp_window_gibbs",x,group_size=6,sweeps=2).shape,(24,))
    def test_one(self):
        a=fit_hdp([[0.]],group_size=1,sweeps=2)
        self.assertEqual(a["labels"].tolist(),[0])
