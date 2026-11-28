import unittest
import numpy as np
from src.raw_observables import raw_image

class Raw(unittest.TestCase):
    def test_image(self):
        x=np.zeros((32,32,3),np.uint8)
        self.assertEqual(raw_image(x,"raw_wavelet").shape,(24,))
        self.assertEqual(raw_image(x,"raw_edge").shape,(1024,3))
        self.assertAlmostEqual(raw_image(x,"raw_texture").sum(),1)
        self.assertAlmostEqual(raw_image(x,"raw_histogram").sum(),3)
