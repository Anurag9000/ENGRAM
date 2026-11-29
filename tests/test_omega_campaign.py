import unittest
import random
import numpy as np
from src.omega_campaign import Worker,compile_bundles
from src.utils import seed_all

class OmegaTests(unittest.TestCase):
    def test_exact_input_cache_and_rng(self):
        w=Worker(max_bytes=4096)
        cfg={"seed":42,"model":{"id":"identity"},"data":{"dataset":"synthetic"}}
        def extract():return np.random.normal(size=8),random.random()
        seed_all(42)
        x,r=w.prepared("vector",cfg,extract)
        expected=x.copy()
        after=(np.random.random(),random.random())
        x[:]=0
        seed_all(42)
        y,s=w.prepared("vector",{**cfg,"output":"other"},extract)
        np.testing.assert_array_equal(y,expected)
        self.assertEqual(r,s)
        self.assertEqual(after,(np.random.random(),random.random()))
        self.assertEqual(w.metrics()["prepared_hits"],1)
        y[:]=1
        seed_all(42)
        z,_=w.prepared("vector",cfg,extract)
        np.testing.assert_array_equal(z,expected)
    def test_budget(self):
        w=Worker(max_bytes=8)
        w.prepared("vector",{},lambda:np.zeros(100))
        self.assertEqual(w.bytes,0)
    def test_gate_and_dependency(self):
        cfg={"device":"cpu","model":{"id":"identity"},"data":{"dataset":"synthetic"}}
        r={"command":"offline","gate":"none","deps":[]}
        self.assertTrue(Worker.eligible(r,cfg,None))
        self.assertFalse(Worker.eligible({**r,"gate":"final"},cfg,None))
        self.assertFalse(Worker.eligible({**r,"deps":["a"]},cfg,None))
        self.assertFalse(Worker.eligible(r,cfg,"cuda"))
        self.assertFalse(Worker.eligible({**r,"command":"train"},cfg,None))
    def test_full_ledger_preservation(self):
        from src.master_campaign import jobs
        ultra=jobs("ultra");omega=jobs("omega")
        self.assertEqual(ultra,omega)
        groups=compile_bundles(omega)
        self.assertEqual(sorted(j for b in groups for j in b["jobs"]),sorted(r["id"] for r in omega))

    def test_pure_expression_gate(self):
        from src.omega_campaign import pure_expression
        source={"source":"embedding"}
        self.assertTrue(pure_expression({"op":"mean","input":source}))
        self.assertTrue(pure_expression({"op":"outer","inputs":[source,source]}))
        self.assertFalse(pure_expression({"op":"mean","input":{"op":"unknown","input":source}}))
        self.assertFalse(pure_expression({"op":"mean"}))

    def test_expression_cache_isolated(self):
        from unittest.mock import patch
        from src.views import ViewExtractor
        from src.observation_contract import Observation
        extractor=object.__new__(ViewExtractor)
        spec={"op":"mean","input":{"source":"embedding"}}
        cache={}
        value=Observation(np.array([1.,2.]),"vector",("feature",),"")
        with patch.dict("os.environ",{"ENGRAM_OMEGA":"1"}),patch.object(extractor,"_eval",return_value=value) as f:
            a=extractor.eval(spec,np.ones(2),cache)
            a.value[:]=9
            b=extractor.eval(spec,np.ones(2),cache)
            np.testing.assert_array_equal(b.value,[1.,2.])
            self.assertEqual(f.call_count,1)
