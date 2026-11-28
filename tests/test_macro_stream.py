import unittest
import numpy as np
from src.macro_stream import MacroStream
from src.utils import fingerprint
class MacroTests(unittest.TestCase):
    def test_modes(self):
        x=np.random.default_rng(2).normal(size=(24,3))
        for mode in MacroStream.MODES:
            m=MacroStream(mode=mode,k=2,maintenance=6,min_samples=3,buffer_size=12)
            for a in x[:12]:
                before=fingerprint(m.snapshot());p=m.predict(a);self.assertEqual(before,fingerprint(m.snapshot()));m.observe(a,p)
            r=MacroStream.restore(m.snapshot())
            for a in x[12:]:
                self.assertEqual(m.observe(a),r.observe(a))
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
            self.assertEqual(m.time,24)
    def test_cap(self):
        m=MacroStream(mode="optics_buffer",max_state_bytes=512)
        with self.assertRaises(MemoryError):m.observe([1.,2.])
        self.assertEqual(m.time,0)
