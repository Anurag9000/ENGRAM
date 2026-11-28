import unittest,tempfile,copy,json
from src.stream_evaluation import evaluate_stream
from src.experiments import run,DEFAULT

def ev(t,p,k,event,new=False,detail=None):
    return dict(t=t,sample_id=t,prediction=p,assigned=k,event=event,new=new,structural_detail=detail or {})
class StreamEvaluation(unittest.TestCase):
    def test_proxy_and_lineage(self):
        trace=[ev(0,None,0,"birth",True),ev(1,None,1,"birth",True),ev(2,1,1,"reinforce"),
               ev(3,0,2,"reactivate",False,{"split":{"parents":[0],"children":[2,3],"unrepresented_parent_support":1}}),
               ev(4,1,1,"reinforce",False,{"retire":{"parents":[3],"lost_support":2}})]
        q=evaluate_stream(trace,[0,1,1,0,1],[1,2],recurrence_gap=3)
        self.assertEqual(q["semantic_first_arrival_novelty_proxy"]["recall"],1.)
        self.assertEqual(q["recurrence"]["reuse_fraction"],1.)
        self.assertEqual(q["lineage"]["surviving_lineages"],2)
        self.assertEqual(q["lineage"]["reported_unrepresented_or_retired_support"],3)
    def test_runner_evaluator_only(self):
        with tempfile.TemporaryDirectory() as d:
            c=copy.deepcopy(DEFAULT);c["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10);c["output"]=d
            c["eval"]["stream_discovery"]=True;c["eval"]["recurrence_gap"]=2
            p,r=run(c);self.assertIn("stream_discovery_evaluator_only",r)
            for line in (p/"events.jsonl").read_text().splitlines():self.assertNotIn("label",json.loads(line))
