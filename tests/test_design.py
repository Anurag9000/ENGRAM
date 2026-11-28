import unittest
from copy import deepcopy
import numpy as np
from src.design import design,assign,promote
from src.experiments import DEFAULT
from src.streams import order_indices
from src.data import apply_shift

class Design(unittest.TestCase):
    def test_design(self):
        axes={"x":[1,2,3],"y":[4,5]}
        for method in ("sobol","latin_hypercube","random"):
            r=design(axes,6,method)
            self.assertEqual(len({(v["x"],v["y"]) for v in r}),6)
            self.assertEqual(r,design(axes,6,method))
        self.assertEqual(len(design({"a":[-1,1],"b":[-1,1],"c":[-1,1]},8,"fractional_factorial")),4)
    def test_shift(self):
        x=np.ones((20,3));ids=np.arange(15)
        z=apply_shift(x,ids,"covariance_rotation")
        np.testing.assert_equal(z[15:],x[15:])
        self.assertFalse(np.array_equal(z,x))
        for k in ("gradual","rare_bursts"):
            y=np.arange(20)%3
            np.testing.assert_equal(np.sort(order_indices(ids,y,k)),ids)
    def test_dry_run(self):
        a=promote({"axes":{"cluster.penalty":[.2,.4]},"trials":2,"rungs":[deepcopy(DEFAULT)]},True)
        self.assertEqual(len(a["history"][0]["results"]),2)
