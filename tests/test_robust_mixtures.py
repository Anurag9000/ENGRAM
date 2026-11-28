import unittest
import numpy as np
from src.robust_mixtures import student_t_fit,factor_fit

class RobustMixture(unittest.TestCase):
    def test_student(self):
        rng=np.random.default_rng(42);x=np.r_[rng.normal(-2,.2,(24,3)),rng.normal(2,.2,(24,3))]
        r=student_t_fit(x,2,iterations=20)
        np.testing.assert_allclose(r["responsibilities"].sum(1),1)
        self.assertEqual(len(np.unique(r["labels"])),2)
        self.assertGreaterEqual(r["log_likelihood"],r["trace"][0]-1e-5)
    def test_factor(self):
        rng=np.random.default_rng(43);u=rng.normal(size=(64,1));x=u@np.array([[1.,2.,3.]])+rng.normal(0,.1,(64,3))
        x[32:]+=5
        for iso in (False,True):
            r=factor_fit(x,2,rank=1,iterations=20,isotropic=iso)
            np.testing.assert_allclose(r["responsibilities"].sum(1),1)
            self.assertTrue(np.all(r["noise"]>0))
            self.assertGreaterEqual(r["log_likelihood"],r["trace"][0]-1e-5)
            if iso:np.testing.assert_allclose(r["noise"],np.repeat(r["noise"][:,0,None],3,axis=1))
