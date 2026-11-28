import unittest
from src.search import expression_space,view_catalog
from src.registry import coverage,METHODS

class TypedGrammar(unittest.TestCase):
    def test_type_filter(self):
        sources=[{"source":"embedding"}]
        ops=[{"id":"covariance"},{"id":"transform.unit"}]
        out,report=expression_space(sources,ops,[],max_depth=2,max_expressions=10,model="identity",return_report=True)
        self.assertGreater(report["counts"]["rejected"],0)
        self.assertTrue(any(v.get("op")=="transform.unit" for v in out))
        self.assertFalse(any(v.get("op")=="covariance" for v in out))
    def test_order(self):
        src=[{"source":"embedding"},{"source":"raw_vector"}]
        out=expression_space(src,[],[{"id":"difference","directional":True},{"id":"product","directional":False,"repeat":True}],model="identity")
        self.assertEqual(sum(v.get("op")=="difference" for v in out),2)
        self.assertEqual(sum(v.get("op")=="product" for v in out),3)
    def test_params(self):
        v,invalid=view_catalog({"expressions":[{"source":"embedding"}],"distances":[{"id":"dist.l2","params":{"bad":1}}]},"identity")
        self.assertEqual(len(v),0);self.assertEqual(len(invalid),1)
    def test_coverage(self):
        r=coverage();self.assertEqual(r["total_identifiers"],len(METHODS))
        self.assertEqual(sum(r["statuses"].values()),len(METHODS))
