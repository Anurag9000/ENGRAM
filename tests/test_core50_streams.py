import tempfile,unittest
from pathlib import Path
import numpy as np
from src.core50 import load_core50,session_partition,TRAIN,TEST
from src.streams import order_indices
from src.data import apply_shift

class Core50Streams(unittest.TestCase):
    def test_local_fixture_and_split(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            for s in TRAIN:
                for o in range(1,51):
                    p=Path(tmp)/f"s{s}"/f"o{o}";p.mkdir(parents=True)
                    Image.new("RGB",(8,8),(s,o,0)).save(p/f"C_{s:02d}_{o:02d}_001.png")
            # Test sessions do not exist yet: development must not open them.
            x,y,ss=load_core50(tmp,stride=1)
            self.assertEqual(x.shape,(400,32,32,3));self.assertEqual(set(ss),set(TRAIN))
            p=session_partition(ss,200,40,40,42)
            self.assertEqual(set(ss[p["development"]]),{9})
            self.assertEqual(set(ss[p["calibration"]]),{11})
            self.assertFalse(set(ss[p["stream"]])&{9,11})
            self.assertTrue(np.all(np.diff(ss[p["stream"]])>=0))
            with self.assertRaises(FileNotFoundError):load_core50(tmp,test=True)
            for s in TEST:
                for o in range(1,51):
                    p=Path(tmp)/f"s{s}"/f"o{o}";p.mkdir(parents=True)
                    Image.new("RGB",(8,8)).save(p/f"C_{s:02d}_{o:02d}_001.png")
            _,yy,tt=load_core50(tmp,test=True,label_level="category")
            self.assertEqual(set(tt),set(TEST));self.assertEqual(set(yy),set(range(10)))
    def test_stream_extensions(self):
        y=np.repeat(np.arange(3),20);ids=np.arange(60)
        for k in ("prior_shift","support_disappearance"):
            a=order_indices(ids,y,k,42)
            self.assertEqual(sorted(a),ids.tolist())
            np.testing.assert_array_equal(a,order_indices(ids,y,k,42))
        a=order_indices(ids,y,"support_disappearance",42)
        self.assertEqual(y[a[0]],y[a[-1]])
        x=np.random.default_rng(0).normal(size=(80,4))
        for k in ("mixed_vector","support_expansion"):
            z=apply_shift(x,ids,k,42,.8)
            np.testing.assert_array_equal(z[60:],x[60:])
            self.assertGreater(np.linalg.norm(z[:60]-x[:60]),0)
