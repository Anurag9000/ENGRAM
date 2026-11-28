import unittest
import tempfile
from copy import deepcopy
import numpy as np
from src.experiments import DEFAULT,run,validate
from src.engrams import Engram
from src.utils import fingerprint
from src.data import partition
from src.streams import order_indices

class Protocol(unittest.TestCase):
    def test_prefix_invariant(self):
        rng=np.random.default_rng(0)
        a=rng.normal(size=(30,4)); b=a.copy(); b[15:]+=100
        m,n=Engram(),Engram()
        for x,y in zip(a[:15],b[:15]):
            self.assertEqual(m.predict(x),n.predict(y))
            m.observe(x); n.observe(y)
        self.assertEqual(fingerprint(m.snapshot()),fingerprint(n.snapshot()))

    def test_partition(self):
        s=partition(30,20,5,5,42)
        self.assertEqual(len(set(np.concatenate(list(s.values())))),30)
        labels=np.arange(30)%3
        for k in ("iid","recurrence","emergence_overlap","class_blocks"):
            self.assertEqual(set(order_indices(s["stream"],labels,k)),set(s["stream"]))

    def test_runner(self):
        with tempfile.TemporaryDirectory() as root:
            cfg=deepcopy(DEFAULT); cfg["output"]=root
            cfg["data"].update(n=60,stream_n=40,development_n=10,calibration_n=10)
            cfg["stream"]["checkpoint_every"]=10
            path,out=run(cfg)
            self.assertTrue((path/"checkpoint.json").exists())
            self.assertFalse(out["official_test_evaluated"])
            _,resumed=run(cfg,resume=path)
            self.assertEqual(out["development"],resumed["development"])

    def test_unimplemented_rejected(self):
        cfg=deepcopy(DEFAULT)
        cfg["transforms"]=[{"id":"dist.kl"}]
        with self.assertRaises(ValueError): validate(cfg)
