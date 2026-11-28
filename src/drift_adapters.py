"""Native alarm adapters and graph-window change scores.

ADWIN/KSWIN retain their upstream update/reset behavior. Their binary alarms
are not treated as continuous p-values or evidence. The first-alarm runner
can either evaluate native alarms directly or rank-calibrate binary path
maxima (conservative, potentially disabling all alarms).
"""
from collections import deque
import numpy as np

class RiverAlarm:
    def __init__(self,method="adwin",max_updates=1000000,**params):
        if method not in ("adwin","kswin") or not isinstance(max_updates,int) or max_updates<1:raise ValueError("Invalid native detector")
        self.method=method;self.max_updates=max_updates;self.params=dict(params)
        self.reset()
    def reset(self):
        from river import drift
        self.detector=(drift.ADWIN if self.method=="adwin" else drift.KSWIN)(**self.params);self.n=0
    def update(self,x):
        x=float(x)
        if not np.isfinite(x):raise ValueError("Finite scalar observation required")
        if self.n>=self.max_updates:raise MemoryError("Native drift monitor update cap")
        self.detector.update(x);self.n+=1
        return float(self.detector.drift_detected)

class ADWIN(RiverAlarm):
    def __init__(self,**params):super().__init__(method="adwin",**params)
class KSWIN(RiverAlarm):
    def __init__(self,**params):super().__init__(method="kswin",**params)

class GraphChange:
    """Adjacent complete windows, weighted kNN graphs, heat-trace discrepancy.

    Nodes represent window observations, not globally shared sample IDs.
    No graph vertex alignment is required for the heat-trace comparison.
    Changes invisible to the chosen graph signature may be missed.
    """
    def __init__(self,window=24,neighbors=4,gamma=1.,times=(.1,1.,10.),max_rows=512):
        from .utils import vector
        if not 1<=neighbors<window<=max_rows or gamma<=0:raise ValueError("Invalid graph window")
        self.window=window;self.neighbors=neighbors;self.gamma=gamma;self.times=vector(times)
        if np.any(self.times<=0):raise ValueError("Positive heat times")
        self.reset()
    def reset(self):self.values=deque(maxlen=2*self.window)
    def update(self,x):
        from .graph_transport import knn_graph
        from .advanced_distances import graph_heat
        a=np.atleast_1d(x).astype(float)
        if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or (self.values and a.shape!=self.values[0].shape):raise ValueError("Fixed finite vector")
        self.values.append(a.copy())
        if len(self.values)<2*self.window:return None
        u,v=np.split(np.stack(self.values),2)
        return graph_heat(knn_graph(u,self.neighbors,self.gamma),knn_graph(v,self.neighbors,self.gamma),self.times)
