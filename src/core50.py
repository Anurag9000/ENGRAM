"""Local CORe50 RGB adapter with session-disjoint evaluation.

Dataset provenance: Lomonaco & Maltoni (2017), https://vlomonaco.github.io/core50/.
This is an ENGRAM session-stream protocol, not the official NI/NC/NIC run lists.
Only training session files are opened during development. Test sessions are
opened exclusively by the locked evaluator. Input resolution is explicitly 32x32
for compatibility with existing image adapters and the common reconstruction target.
"""
from pathlib import Path
import re
import numpy as np

TRAIN=(1,2,4,5,6,8,9,11)
TEST=(3,7,10)

def load_core50(root,test=False,stride=5,label_level="object"):
    from PIL import Image
    if not isinstance(stride,int) or stride<1 or label_level not in ("object","category"):
        raise ValueError("Invalid CORe50 stride or label level")
    root=Path(root);rows=[];labels=[];sessions=[]
    for s in TEST if test else TRAIN:
        for o in range(1,51):
            folder=root/f"s{s}"/f"o{o}"
            if not folder.is_dir():raise FileNotFoundError(str(folder))
            frames=[]
            for p in folder.glob("*.png"):
                m=re.fullmatch(r"C_(\d+)_(\d+)_(\d+)\.png",p.name)
                if m is None or tuple(map(int,m.groups()[:2]))!=(s,o):
                    raise ValueError("Invalid CORe50 filename: "+str(p))
                frames.append((int(m.group(3)),p))
            if not frames or len({i for i,_ in frames})!=len(frames):
                raise ValueError("Missing or duplicate CORe50 frames: "+str(folder))
            for _,p in sorted(frames)[::stride]:
                with Image.open(p) as im:
                    rows.append(np.asarray(im.convert("RGB").resize((32,32),Image.Resampling.BILINEAR)).copy())
                labels.append(o-1 if label_level=="object" else (o-1)//5);sessions.append(s)
    return np.stack(rows),np.asarray(labels),np.asarray(sessions)

def session_partition(sessions,stream_n,development_n,calibration_n,seed,development_session=9,calibration_session=11):
    if development_session==calibration_session or development_session not in TRAIN or calibration_session not in TRAIN:
        raise ValueError("Separate training sessions required for development/calibration")
    rng=np.random.default_rng(seed);sessions=np.asarray(sessions)
    pools={"stream":np.flatnonzero(~np.isin(sessions,[development_session,calibration_session])),
           "development":np.flatnonzero(sessions==development_session),
           "calibration":np.flatnonzero(sessions==calibration_session)}
    out={}
    for k,n in zip(pools,(stream_n,development_n,calibration_n)):
        if not isinstance(n,int) or not 1<=n<=len(pools[k]):raise ValueError("CORe50 split exceeds available frames: "+k)
        out[k]=np.sort(rng.choice(pools[k],n,replace=False))
    return out
