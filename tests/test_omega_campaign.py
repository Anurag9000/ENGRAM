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

    def test_dependency_closure(self):
        from src.omega_campaign import dependency_closure
        rows=[{"id":"a","deps":[]},{"id":"b","deps":["a"]},
              {"id":"c","deps":[],"canonical_job":"b"}]
        self.assertEqual(dependency_closure(rows,["c"]),{"a","b","c"})
        with self.assertRaises(ValueError):dependency_closure(rows,["missing"])

    def test_evidence_planning_shared_dependency(self):
        from src.omega_evidence import solve
        rows=[{"id":i,"command":"train","gate":"none","deps":d} for i,d in
              [("a",[]),("b",["a"]),("c",[])]]
        req=[{"id":"r"+str(i),"hypothesis":"H%02d"%i,"alternatives":[["b"],["c"]]} for i in range(1,17)]
        spec={"requirements":req,"mandatory":["a"],"costs":{"a":1,"b":1,"c":3},"review_note":"Test fixture only"}
        r=solve(rows,spec)
        self.assertEqual(r["selected_ids"],["a","b"])
        self.assertEqual(r["additional_cost"],2)
        self.assertTrue(r["optimal_within_reviewed_spec"])
        with self.assertRaises(ValueError):solve(rows,{**spec,"requirements":req[:-1]})
        with self.assertRaises(ValueError):solve(rows,spec,unavailable={"a"})

    def test_offline_worker_matches_standalone(self):
        import io,json,tempfile
        from pathlib import Path
        from src.offline_experiment import run_offline
        from src.multiview_experiment import run_multiview
        from src.master_campaign import ROOT
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            worker=Worker()
            for file,command,algorithm,params,runner in [
                ("smoke.json","offline","kmeans",{"n_clusters":5,"random_state":42},run_offline),
                ("multiview.json","multiview-offline","multiview_kmeans",{"k":5,"seed":42},run_multiview),
            ]:
                cfg=json.loads((ROOT/"configs"/file).read_text())
                cfg["data"].update(n=120,stream_n=80,development_n=20,calibration_n=20)
                base={**cfg,"output":str(root/(command+"-standalone"))}
                ref,summary=runner(base,algorithm,params)
                r={"command":command,"algorithm":algorithm,"params":params,"gate":"none","deps":[]}
                self.assertTrue(worker.eligible(r,cfg,None))
                for i in range(2):
                    output=root/(command+"-worker-"+str(i))
                    worker.run(r,{**cfg,"output":str(output)},io.StringIO(),io.StringIO())
                    result=next(output.rglob("assignments.npy"))
                    np.testing.assert_array_equal(np.load(ref/"assignments.npy"),np.load(result))
                    actual=json.loads(next(result.parent.glob("summary*.json")).read_text())
                    self.assertEqual(actual,summary)
            self.assertEqual(worker.metrics()["prepared_hits"],2)

    def test_runtime_omega_plan(self):
        import json,tempfile
        from pathlib import Path
        from src.master_campaign import initialize
        from src.omega_campaign import bundle_status,bundle_selection
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=initialize(root,suite="omega")
            plan=json.loads((root/"omega_bundles.json").read_text())
            self.assertEqual(plan["scientific_rows"],len(rows))
            ids=bundle_selection(rows,[plan["bundles"][0]["id"]])
            self.assertTrue(all(r["id"] in ids for r in rows if r["stage"]=="preflight"))
            bundle_status(root,rows)
            self.assertTrue((root/"omega_bundle_status.json").exists())

    def test_plain_dino_token_reuse(self):
        import tempfile
        from unittest.mock import patch
        try:import torch
        except ImportError:self.skipTest("torch unavailable")
        from src.models import DINO
        from src.observation_bank import ObservationBank
        class Model:
            def __init__(self):self.calls=0
            def forward_features(self,x):
                self.calls+=1
                return {"x_norm_patchtokens":torch.arange(12.).reshape(1,3,4),
                        "x_norm_clstoken":torch.arange(4.).reshape(1,4),
                        "x_norm_regtokens":torch.arange(8.).reshape(1,2,4)}
        with tempfile.TemporaryDirectory() as d:
            encoder=object.__new__(DINO)
            encoder.model=Model()
            encoder.preprocess=lambda x:torch.ones((1,3,2,2))
            encoder.observation_bank=ObservationBank(d,{"id":"fixture"},"weights")
            image=np.ones((2,2,3),dtype=np.uint8)
            sources=("patch_tokens","cls_token","register_tokens")
            with patch.dict("os.environ",{"ENGRAM_OMEGA":"0"}):
                expected=[encoder.probe(image,{"source":s}) for s in sources]
            self.assertEqual(encoder.model.calls,3)
            with patch.dict("os.environ",{"ENGRAM_OMEGA":"1"}):
                actual=[encoder.probe(image,{"source":s}) for s in sources]
            self.assertEqual(encoder.model.calls,4)
            for (a,aa),(b,bb) in zip(expected,actual):
                np.testing.assert_array_equal(a,b)
                self.assertEqual(aa,bb)
