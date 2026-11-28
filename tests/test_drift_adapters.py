import unittest,importlib.util
import numpy as np
from src.drift_adapters import GraphChange,ADWIN,KSWIN
from src.sequential import path_scores,first_alarm
class DriftAdapters(unittest.TestCase):
    def test_graph(self):
        a=np.arange(8.)[:,None];d=GraphChange(window=8,neighbors=2)
        scores=[d.update(x) for x in np.r_[a,a+10]]
        self.assertIsNone(scores[0]);self.assertAlmostEqual(scores[-1],0,places=10)
        d.reset()
        scores=[d.update(x) for x in np.r_[a,a*2]]
        self.assertGreater(scores[-1],0)
    @unittest.skipUnless(importlib.util.find_spec("river"),"Optional River")
    def test_native(self):
        x=np.r_[np.zeros(300),np.ones(300)]
        for spec in ({"id":"adwin","delta":.01},{"id":"kswin","alpha":.01,"window_size":60,"stat_size":20,"seed":42}):
            alarm=first_alarm(spec,x,.5)
            self.assertIsNotNone(alarm);self.assertGreaterEqual(alarm,300)
            self.assertTrue(set(path_scores(spec,x)).issubset({0.,1.}))
        d=ADWIN(max_updates=1);d.update(0)
        with self.assertRaises(MemoryError):d.update(0)
