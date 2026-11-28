"""Sequential evidence. Threshold calibration is separate from these recurrences."""
from dataclasses import dataclass
import numpy as np

@dataclass
class CUSUM:
    reference:float=0.
    tolerance:float=.1
    threshold:float=5.
    value:float=0.
    def update(self,x):
        self.value=max(0.,self.value+float(x)-self.reference-self.tolerance)
        return self.value>=self.threshold

@dataclass
class EWMA:
    rate:float=.1
    value:float=0.
    def update(self,x):
        if not 0<self.rate<=1: raise ValueError("Invalid EWMA rate")
        self.value=self.rate*float(x)+(1-self.rate)*self.value
        return self.value

@dataclass
class PageHinkley:
    tolerance:float=.01
    threshold:float=5.
    n:int=0
    mean:float=0.
    cumulative:float=0.
    minimum:float=0.
    def update(self,x):
        self.n+=1; self.mean+=(x-self.mean)/self.n
        self.cumulative+=x-self.mean-self.tolerance
        self.minimum=min(self.minimum,self.cumulative)
        return self.cumulative-self.minimum>self.threshold
