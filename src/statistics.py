"""Numerical summaries with explicit axes and finite-sample checks."""
from dataclasses import dataclass
import numpy as np
from scipy import stats

@dataclass
class Moments:
    n: int
    mean: np.ndarray
    m2: np.ndarray

    @classmethod
    def empty(cls, d):
        return cls(0, np.zeros(d), np.zeros(d))

    def add(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape != self.mean.shape or not np.isfinite(x).all():
            raise ValueError("Invalid observation")
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def variance(self):
        if self.n < 2:
            raise ValueError("Sample variance requires n >= 2")
        return np.maximum(self.m2 / (self.n - 1), 0)

    def merge(self, other):
        if self.mean.shape != other.mean.shape:
            raise ValueError("Dimension mismatch")
        if not self.n:
            return Moments(other.n, other.mean.copy(), other.m2.copy())
        if not other.n:
            return Moments(self.n, self.mean.copy(), self.m2.copy())
        n = self.n + other.n
        delta = other.mean - self.mean
        return Moments(n, self.mean + delta * other.n / n,
                       self.m2 + other.m2 + delta**2 * self.n * other.n / n)

def covariance(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("Covariance requires sample-by-feature array and >=2 rows")
    a = x - x.mean(axis=0)
    return a.T @ a / (len(a)-1)

def gram(x, sample=False):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x):
        raise ValueError("Gram requires a nonempty matrix")
    return x @ x.T if sample else x.T @ x / len(x)

def spectral_entropy(x):
    s = np.linalg.svd(np.asarray(x), compute_uv=False)
    if not s.sum() > 0:
        raise ValueError("Zero spectrum")
    p = s[s > 0] / s.sum()
    return float(-np.dot(p, np.log(p)))

def entropy(p):
    p = np.asarray(p, dtype=float)
    if np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError("Expected probability mass")
    q = p[p > 0]
    return float(-np.dot(q, np.log(q)))

def effective_rank(x):
    return float(np.exp(spectral_entropy(x)))

def summary(x, axis=0):
    x = np.asarray(x, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid sample")
    return {"mean": x.mean(axis=axis), "median": np.median(x, axis=axis),
            "std": x.std(axis=axis), "mad": stats.median_abs_deviation(x, axis=axis),
            "rms": np.sqrt(np.mean(x*x, axis=axis)),
            "quantiles": np.quantile(x, [0.05, .25, .5, .75, .95], axis=axis)}
