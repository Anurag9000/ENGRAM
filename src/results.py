"""Immutable summaries; lightweight JSON/CSV reporting."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

def report(root):
    groups=defaultdict(list)
    for path in sorted(Path(root).rglob("summary.json")):
        r=json.loads(path.read_text())
        if "mode" in r: groups[r["mode"]].append(r)
    result=[]
    for mode,rows in groups.items():
        result.append({"mode":mode,"runs":len(rows),
            "components_mean":float(np.mean([r["components"] for r in rows])),
            "development_accuracy_mean":float(np.mean([r["development"]["semantic"]["accuracy"] for r in rows]))})
    return result
