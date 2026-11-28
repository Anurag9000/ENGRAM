import unittest
import numpy as np
from src.engrams import Engram
from src.statistics import Moments,covariance
from src.divergences import l2sq,cosine,kl,js,bures2,mmd2
from src.utils import unit,fingerprint
from src.mixtures import log_vmf_c,vmf_predictive
from src.calibration import fit_mapping,predict_labels

class Core(unittest.TestCase):
    def test_geometry(self):
        a,b=unit([1,2]),unit([2,-1])
        self.assertAlmostEqual(l2sq(a,b),2*cosine(a,b))
        self.assertAlmostEqual(js([.5,.5],[.5,.5]),0)
        self.assertTrue(np.isinf(kl([1,0],[0,1])))
        self.assertAlmostEqual(bures2(np.eye(2),4*np.eye(2)),2)
        self.assertAlmostEqual(mmd2([[0,1],[1,0]],[[0,1],[1,0]]),0)

    def test_moments(self):
        x=np.arange(20).reshape(10,2)
        a,b=Moments.empty(2),Moments.empty(2)
        for row in x[:4]: a.add(row)
        for row in x[4:]: b.add(row)
        c=a.merge(b)
        np.testing.assert_allclose(c.mean,x.mean(0))
        np.testing.assert_allclose(c.variance(),x.var(0,ddof=1))

    def test_vmf_uniform(self):
        self.assertAlmostEqual(log_vmf_c(3,0),-np.log(4*np.pi))
        self.assertAlmostEqual(vmf_predictive([1,0,0],Moments.empty(3),10),-np.log(4*np.pi))

    def test_modes_and_resume(self):
        xs=np.random.default_rng(1).normal(size=(20,4))
        for mode in Engram.MODES:
            a=Engram(mode=mode,max_state_bytes=10000)
            for x in xs[:10]: a.observe(x)
            b=Engram.restore(a.snapshot())
            for x in xs[10:]:
                self.assertEqual(a.predict(x),b.predict(x))
                self.assertEqual(a.observe(x),b.observe(x))
            self.assertEqual(fingerprint(a.snapshot()),fingerprint(b.snapshot()))

    def test_cold_start_and_calibration(self):
        e=Engram(penalty=.25)
        self.assertIsNone(e.predict([0,0])["id"])
        e.observe([0,0]); e.observe([2,2])
        self.assertEqual(len(e.components),2)
        before=fingerprint(e.snapshot())
        mapping=fit_mapping(e,[[0,0],[2,2]],[7,7])
        np.testing.assert_equal(predict_labels(e,[[0,0],[2,2]],mapping),[7,7])
        self.assertEqual(before,fingerprint(e.snapshot()))

    def test_capacity(self):
        e=Engram(penalty=0,max_components=1,exemplars=0)
        e.observe([0,0])
        self.assertEqual(e.observe([1,0])["kind"],"capacity_reject")
        self.assertEqual(len(e.components),1)

if __name__=="__main__": unittest.main()
