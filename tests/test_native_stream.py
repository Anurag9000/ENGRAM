import unittest,importlib.util
import numpy as np
from src.utils import fingerprint
@unittest.skipUnless(importlib.util.find_spec("river"),"Optional River")
class NativeStreamTests(unittest.TestCase):
    def test_replay(self):
        from src.native_stream import NativeStream
        x=np.r_[np.random.default_rng(2).normal(0,.02,(20,2)),np.random.default_rng(3).normal(2,.02,(20,2))]
        cases={"denstream":{"n_samples_init":10,"epsilon":.4,"stream_speed":1,"decaying_factor":.01,"mu":3,"beta":.75},
               "dbstream":{"clustering_threshold":.4,"minimum_weight":1.},"clustream":{"max_micro_clusters":4,"n_macro_clusters":2,"time_gap":5}}
        for mode,params in cases.items():
            m=NativeStream(mode=mode,native_params=params,max_updates=40)
            for a in x[:30]:
                h=fingerprint(m.snapshot());m.predict(a);self.assertEqual(h,fingerprint(m.snapshot()));m.observe(a)
            r=NativeStream.restore(m.snapshot())
            for a in x[30:]:
                self.assertEqual(m.predict(a),r.predict(a));self.assertEqual(m.observe(a),r.observe(a))
            self.assertEqual(fingerprint(m.snapshot()),fingerprint(r.snapshot()))
            self.assertGreater(len(m.components),0)
            with self.assertRaises(MemoryError):m.observe([0,0])
