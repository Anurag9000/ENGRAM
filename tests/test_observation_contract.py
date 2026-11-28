import unittest
import numpy as np
from src.views import ViewExtractor,Observation
from src.observation_contract import paired_rows,Score
from src.registry import rows
from dataclasses import replace

class ObservationContracts(unittest.TestCase):
    def test_window_provenance(self):
        v=[{"id":"w","expression":{"source":"window"},"distance":"dist.energy2"}]
        ext=ViewExtractor(None,v,model_kind="window")
        a=ext.extract_observations(np.array([[1.,2.],[3.,4.]]),sample_ids=(10,20),time_range=(3,4))[0]
        self.assertEqual(a.axes,("sample","feature"));self.assertEqual(a.row_ids,(10,20))
        self.assertEqual(a.fit_scope,"current_observation")
        self.assertEqual(len(paired_rows(a,a)),2)
        with self.assertRaises(ValueError):paired_rows(a,replace(a,row_ids=(20,10)))
        with self.assertRaises(ValueError):ext.extract_observations(a.value,sample_ids=(10,))
    def test_score_and_metadata(self):
        with self.assertRaises(ValueError):Score(None,"smaller","unavailable")
        self.assertIsNone(Score(None,"smaller","unavailable",invalid_reason="support").value)
        a=next(v for v in rows() if v["id"]=="dist.l2")
        self.assertTrue(a["contract"]["metric"])
        self.assertEqual(a["contract"]["fit_scope"],"stateless")
