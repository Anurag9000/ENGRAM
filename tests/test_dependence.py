import unittest
import numpy as np
from src import dependence as d, more_distances as m, density_signatures as s
from src.views import ViewExtractor

class Dependence(unittest.TestCase):
    def test_stats(self):
        self.assertAlmostEqual(d.factorial_moment([1,2,3],2),8/3)
        self.assertEqual(d.extremal_index([0,3,3,0,3],2),2/3)
        self.assertAlmostEqual(d.conditional_entropy([0,1,0,1],[0,1,0,1]),0)
        np.testing.assert_allclose(d.weighted_welford([[0,2],[2,4]],[1,1]),[1,3,1,1])
    def test_discrepancies(self):
        a=[.1,.9];b=[.4,.6]
        for f in (m.density_power,m.gamma_divergence,m.general_f):
            self.assertAlmostEqual(f(a,a),0);self.assertGreater(f(a,b),0)
        self.assertLess(m.levy([0,1],[0,1]),1e-6)
        self.assertAlmostEqual(m.levy([0],[2]),1,places=6)
    def test_signatures(self):
        np.testing.assert_equal(s.ecdf([0,1,2],[0,1,2]),[1/3,2/3,1])
        src={"source":"window"}
        v=[{"id":"rff","expression":{"op":"repr.kernel_mean_embedding","input":src,"params":{"dimension":8}},"distance":"dist.l2"},
           {"id":"conditional","expression":{"op":"interaction.conditional_covariance","inputs":[src,{"op":"column","input":src,"params":{"index":0}}],"params":{"level":0}},"distance":"dist.bures2"}]
        out=ViewExtractor(None,v,model_kind="window").extract([[0,1],[0,2],[1,3]])
        self.assertEqual(out[0].shape,(8,));self.assertEqual(out[1].shape,(2,2))
