"""Structural evidence helpers. Not yet integrated into the main learner."""
from .statistics import Moments

def merge_moments(a,b):
    return a.merge(b)

def dormant(component,time,threshold):
    return time-component.last_seen>=threshold
