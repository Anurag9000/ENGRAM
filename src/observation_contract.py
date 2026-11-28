"""Explicit typed observation and score contracts.

Unknown provenance is represented by None, not fabricated metadata.
Alignment names alone cannot prove row correspondence across observations;
callers of cross-observation operators must supply matching row IDs.
"""
from dataclasses import dataclass,field
import numpy as np

@dataclass(frozen=True)
class Observation:
    value:np.ndarray
    kind:str
    axes:tuple
    alignment:str=""
    sample_ids:tuple=()
    time_range:tuple|None=None
    model_id:str|None=None
    fit_scope:str|None=None
    normalization:str|None=None
    metadata:dict=field(default_factory=dict)
    row_ids:tuple=()
    def __post_init__(self):
        a=np.asarray(self.value)
        if a.ndim!=len(self.axes) or not a.size or not np.isfinite(a).all():raise ValueError("Observation axes or finite-value contract")
        if self.row_ids and (a.ndim<1 or len(self.row_ids)!=len(a) or len(set(self.row_ids))!=len(self.row_ids)):
            raise ValueError("Observation row IDs mismatch")
        if self.time_range is not None and (len(self.time_range)!=2 or self.time_range[0]>self.time_range[1]):
            raise ValueError("Invalid observation time range")
        if self.fit_scope not in (None,"stateless","current_observation","past_only","independent_frozen","offline"):
            raise ValueError("Invalid fit scope")
    def provenance(self):
        return {"kind":self.kind,"axes":list(self.axes),"shape":list(self.value.shape),"alignment":self.alignment,
                "sample_ids":list(self.sample_ids),"time_range":self.time_range,"model_id":self.model_id,
                "fit_scope":self.fit_scope,"normalization":self.normalization,"metadata":self.metadata}

@dataclass(frozen=True)
class Score:
    value:float|None
    direction:str
    estimator_status:str
    support:int|None=None
    cost_seconds:float|None=None
    invalid_reason:str|None=None
    def __post_init__(self):
        if self.direction not in ("smaller","larger"):raise ValueError("Score direction")
        if self.value is None:
            if not self.invalid_reason:raise ValueError("Unavailable score requires a reason")
        elif not np.isfinite(self.value):raise ValueError("Nonfinite score requires unavailable status")
        if self.support is not None and self.support<0:raise ValueError("Invalid support")
        if self.cost_seconds is not None and (not np.isfinite(self.cost_seconds) or self.cost_seconds<0):raise ValueError("Invalid cost")

def paired_rows(*obs):
    if len(obs)<2:raise ValueError("At least two paired observations")
    first=obs[0]
    if not first.alignment or not first.row_ids:raise ValueError("Explicit aligned row IDs required")
    for other in obs[1:]:
        if (other.alignment!=first.alignment or other.row_ids!=first.row_ids or
            other.sample_ids!=first.sample_ids or other.time_range!=first.time_range):
            raise ValueError("Mismatched paired observation provenance")
    return tuple(o.value for o in obs)

def axis_names(kind,value,alignment=""):
    a=np.asarray(value)
    if a.ndim==1:return ("feature",)
    if a.ndim==2:
        if kind in ("psd","spd","matrix") and not alignment:return ("matrix_row","matrix_column")
        if kind=="manifold":return ("point","point")
        return (("sample" if alignment=="window_samples" else "aligned_row" if alignment else "row"),"feature")
    return tuple("axis_"+str(i) for i in range(a.ndim))
