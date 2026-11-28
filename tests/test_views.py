import unittest
import numpy as np
from src.views import ViewExtractor,validate_views
from src.view_engrams import ViewEngram
from src.utils import fingerprint

VIEWS=[{"id":"a","expression":{"source":"embedding"},"distance":"dist.l2sq","scale":1.},
       {"id":"b","expression":{"op":"summary","input":{"source":"raw_vector"}},"distance":"dist.l2","scale":2.}]

class Views(unittest.TestCase):
    def test_extraction_and_birth(self):
        ext=ViewExtractor(None,VIEWS)
        e=ViewEngram(VIEWS,penalty=.1,birth_support=2,exemplars=2)
        x=ext.extract([1,2,3]);y=ext.extract([3,2,1])
        self.assertEqual(e.observe(x)["kind"],"candidate")
        self.assertEqual(e.observe(x)["kind"],"birth")
        self.assertEqual(e.observe(y)["kind"],"candidate")
        self.assertEqual(e.observe(y)["kind"],"birth")
        self.assertEqual(len(e.components),2)
        restored=ViewEngram.restore(e.snapshot())
        self.assertEqual(fingerprint(e.snapshot()),fingerprint(restored.snapshot()))
        self.assertEqual(e.predict(x),restored.predict(x))
    def test_incompatible(self):
        with self.assertRaises(ValueError):
            validate_views([{"id":"bad","expression":{"source":"embedding"},"distance":"dist.kl"}],"identity")
    def test_expiry(self):
        e=ViewEngram(VIEWS,birth_support=3,candidate_ttl=1)
        x=ViewExtractor(None,VIEWS).extract([1,2,3])
        self.assertEqual(e.observe(x)["kind"],"candidate")
        self.assertEqual(len(e.observe(x)["expired_candidates"]),1)
