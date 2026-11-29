import unittest,tempfile
from pathlib import Path
from src.master_campaign import jobs,validate_jobs,initialize,execute,summarize,resolve_config,ROOT

class MasterCampaignTests(unittest.TestCase):
    def test_manifest_integrity(self):
        rows=validate_jobs(jobs("exhaustive"))
        self.assertGreater(len(rows),1000)
        self.assertTrue(any(r["gate"]=="final" for r in rows))
        self.assertTrue(all(r["deps"] for r in rows if r["command"]=="test-evaluate"))
        self.assertEqual(len(set(r["id"] for r in rows)),len(rows))
        for r in rows:
            if r["config"]:resolve_config(r)
    def test_static_plan_and_small_execution(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=initialize(root,False)
            # Select one small integrated training/inference job.
            t=next(r for r in rows if r["command"]=="train" and r["gate"]=="none" and not r["deps"] and not r.get("preflight_status"))
            sub=[t]+[r for r in rows if r["command"] in ("calibrate","evaluate") and t["id"] in r["deps"]]
            result=execute(root,sub)
            self.assertEqual(result["counts"],{"completed":1})
            self.assertTrue((root/"job_ledger.csv").is_file())
            self.assertEqual(execute(root,sub)["counts"],{"completed":1})

    def test_numeric_fixture_and_report(self):
        from src.campaign_probe import probe_plan,run_probe
        from src.campaign_results import aggregate_results
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            self.assertIsNone(probe_plan("dist.l2"))
            self.assertEqual(run_probe("dist.l2",p/"probe.json")["status"],"completed")
            self.assertIsNotNone(probe_plan("cluster.dp_means"))
            self.assertEqual(aggregate_results(p,[],p/"report")["result_records"],0)

    def test_aligned_window_expansion(self):
        from src.master_campaign import window_expansion
        from src.registry import rows
        plan,rejected=window_expansion(rows())
        self.assertGreater(len(plan),0)
        self.assertTrue(any(r["patch"]["window_views"][0]["expression"].get("op")=="interaction.dhsic" and
                            len(r["patch"]["window_views"][0]["expression"].get("inputs",[]))==4 for r in plan))
        self.assertTrue(all(r["command"]=="regime" for r in plan))

    def test_focused_coverage(self):
        rows=validate_jobs(jobs("focused"))
        self.assertLess(len(rows),1500)
        self.assertFalse(any(r["command"] in ("calibrate","evaluate","test-evaluate") for r in rows))
        self.assertEqual(len([r for r in rows if r["command"]=="blocked"]),10)
        self.assertEqual(len({h for r in rows for h in r["hypotheses"]}),16)
        from src.diagnostic_suite import run_diagnostics
        with tempfile.TemporaryDirectory() as d:
            s=run_diagnostics({"seed":42,"windows_per_regime":4},Path(d)/"diagnostic.json")
            self.assertGreater(s["cases"],10)
            self.assertTrue(all(0<=q["auc"]<=1 for q in s["comparisons"] if q["auc"] is not None))

    def test_promotion_requires_matched_seed_groups(self):
        from src.focused_promotion import candidates,followup
        from src.utils import atomic_json
        from src.experiments import DEFAULT
        import copy
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[]
            for mode in ("dp_means","hybrid"):
                for seed in (42,43,44):
                    id=mode+str(seed);run=root/id;cfg=copy.deepcopy(DEFAULT)
                    cfg["seed"]=seed;cfg["cluster"]={"mode":mode,"penalty":.4,"exemplars":5 if mode=="hybrid" else 0}
                    atomic_json(run/"config.json",cfg)
                    atomic_json(run/"manifest.json",{"data_hash":str(seed),"split_hashes":{"stream":str(seed)}})
                    atomic_json(run/"summary.json",{"label_free_selection":{"relative_mse":.5,"coverage":.9,"target":"raw"},"state_bytes_estimate":100,"stream_latency_s":1.})
                    atomic_json(root/"state"/(id+".json"),{"status":"completed","run":str(run)})
                    rows.append({"id":id,"command":"train","stage":"core_stream","deps":[],"hypotheses":["H02"]})
            c=candidates(root,rows);self.assertEqual(len(c),2)
            sel=root/"selection.json";atomic_json(sel,{"candidates":[r["candidate"] for r in c]})
            res=followup(root,rows,root/"next",sel,"intermediate")
            self.assertEqual(res["training_runs"],6)
            p=initialize(root/"next",suite="followup");self.assertEqual(len(p),6)
            self.assertTrue(all(r["gate"]=="confirm_synthetic" for r in p))

    def test_ultra_plan_and_event_complete(self):
        from src.ultra_campaign import deferred
        from src.event_complete import generate,PHASES
        rows=validate_jobs(jobs("ultra"))
        self.assertLess(len(rows),550)
        self.assertGreater(len(rows),400)
        self.assertFalse({r["id"] for r in rows}&{r["id"] for r in deferred()})
        self.assertEqual(len({h for r in rows for h in r["hypotheses"]}),16)
        import numpy as np
        x,y,s,t=generate(42,150,8,100,25,25)
        self.assertEqual(x.shape,(150,8))
        self.assertEqual(len(t["phase"]),100)
        self.assertEqual(set(t["phase"]),set(range(len(PHASES))))
        self.assertEqual(len(set(s["stream"])&set(s["development"])),0)
        self.assertEqual(len(set(t["local_mode"])),4)
        self.assertTrue(np.array_equal(x,generate(42,150,8,100,25,25)[0]))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan=initialize(p)
            self.assertTrue((p/"deferred_jobs.json").exists())
            self.assertLess(len(plan),560)

    def test_observation_bank_and_detector_reuse(self):
        import numpy as np
        from src.observation_bank import ObservationBank
        from src.detector_experiment import run_detector
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);b=ObservationBank(root/"bank",{"id":"fixture"},"abc")
            calls=[]
            def compute():calls.append(1);return (np.arange(4.),),"rows"
            x=np.array([1.,2.])
            a,align=b.get(x,{"source":"x"},compute)
            c,align2=b.get(x,{"source":"x"},compute)
            self.assertEqual(len(calls),1);self.assertEqual(align,align2)
            self.assertTrue(np.array_equal(a[0],c[0]))
            b.get(x,{"source":"y"},compute);self.assertEqual(len(calls),2)
            cfg={"seed":42,"detector":{"id":"mosum","window":4},"horizon":24,"calibration_paths":19,"evaluation_paths":4,
                 "alpha":.1,"shared_cache":str(root/"paths"),"output":str(root/"one")}
            _,a=run_detector(cfg);cfg["output"]=str(root/"two");_,b=run_detector(cfg)
            self.assertEqual(a["threshold"],b["threshold"])
            self.assertEqual(a["null_alarm_fraction"],b["null_alarm_fraction"])
            self.assertTrue(all(b["cache_hits"].values()))

    def test_exact_dedup_preserves_seed_and_event_runner(self):
        from src.ultra_campaign import canonicalize
        from src.experiments import run,DEFAULT
        import copy
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=copy.deepcopy(DEFAULT)
            cfg["data"].update(n=150,d=8,classes=3,stream_n=100,development_n=25,calibration_n=25)
            cfg["stream"].update(kind="event_complete",checkpoint_every=25)
            cfg["eval"].update(label_free_selection=True,stream_discovery=True,checkpoint_probes=True)
            cfg["output"]=str(root/"runs")
            a={"id":"A","command":"train","config":"","inline_config":cfg,"patch":{},"params":{},"algorithm":"","gate":"none","deps":[]}
            b=copy.deepcopy(a);b["id"]="B";b["inline_config"]["name"]="other"
            c=copy.deepcopy(a);c["id"]="C";c["inline_config"]["seed"]=43
            self.assertEqual(len(canonicalize([a,b,c])),1)
            self.assertEqual(b["canonical_job"],"A")
            p,s=run(cfg)
            self.assertEqual(len(s["event_complete_evaluator_only"]["phases"]),8)
            self.assertIn("learner_latency_s",s)
            self.assertTrue((p/"event_truth_evaluator_only.json").exists())

    def test_replication_uses_selected_group_only(self):
        from src.ultra_campaign import replicate,deferred
        from src.utils import atomic_json
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"initial";rows=initialize(root)
            groups={r["replication_group"] for r in deferred()}
            row=next(r for r in rows if r.get("replication_group") in groups and r["command"]=="train" and not r["deps"] and not r.get("canonical_job") and not r.get("preflight_status"))
            atomic_json(root/"state"/(row["id"]+".json"),{"status":"completed","attempts":1,"attempt":str(root/"fake")})
            sel=Path(d)/"selection.json";atomic_json(sel,{"groups":[row["replication_group"]]})
            dest=Path(d)/"replication";res=replicate(root,rows,dest,sel)
            self.assertEqual(res["new_jobs"],2)
            self.assertEqual(res["carried"],1)
            self.assertEqual(len(initialize(dest,suite="replication")),3)
