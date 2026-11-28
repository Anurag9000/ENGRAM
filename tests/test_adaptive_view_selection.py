import unittest,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.views import ViewExtractor
from src.adaptive_view_selection import AdaptiveViewEngram
from src.experiments import feature_fn,make_learner,restore_learner

class TestAdaptiveViewSelection(unittest.TestCase):
    def config(self):
        return json.loads(Path("configs/adaptive_view_selection.json").read_text())
    def test_real_subset_extraction(self):
        cfg=self.config();extractor=ViewExtractor(None,cfg["views"],"identity")
        with patch.object(extractor,"source",wraps=extractor.source) as spy:
            z=extractor.extract_subset(np.array([1.,2.]),(0,))
            self.assertEqual(spy.call_count,1)
        self.assertIsNotNone(z[0]);self.assertIsNone(z[1]);self.assertIsNone(z[2])
    def test_causal_budget_resume(self):
        cfg=self.config();fn,_=feature_fn(cfg);m=make_learner(cfg)
        rng=np.random.default_rng(19);seen=set()
        for t in range(40):
            ids=m.selected_indices();seen.update(ids)
            self.assertIn(0,ids);self.assertLessEqual(len(ids),2)
            self.assertLessEqual(sum(m.costs[i] for i in ids),4)
            z=fn.subset(rng.normal(size=8)+(t%2)*4,ids)
            before=m.snapshot();a=m.predict(z);self.assertEqual(before,m.snapshot())
            e=m.observe(z,a);self.assertEqual(e["view_count"],len(ids))
        self.assertEqual(seen,{0,1,2})
        self.assertEqual(m.acquired[0],40);self.assertLess(m.acquired.sum(),120)
        r=restore_learner(m.snapshot());x=rng.normal(size=8)
        self.assertEqual(m.selected_indices(),r.selected_indices())
        z=fn.subset(x,m.selected_indices());self.assertEqual(m.observe(z),r.observe(z))
        self.assertEqual(m.snapshot(),r.snapshot())
        before=m.snapshot();m.predict(fn(x),allow_new=False);self.assertEqual(before,m.snapshot())
