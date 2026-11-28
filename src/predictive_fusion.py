"""Normalized predictive models on the same joint multiview observation.

Alternative NIG priors support conditional sequential model averaging. Fixed
Gaussian copulas combine proper univariate Student predictive marginals.
With dependence, NIG marginal updates are a composite-likelihood approximation,
not exact conjugate inference for the joint copula model.
"""
import numpy as np
from scipy.special import logsumexp,ndtri_exp
from scipy.stats import t
from .mixtures import nig_predictive

def normalize_priors(priors,n):
    if not isinstance(priors,list) or len(priors)!=n:raise ValueError("One prior per view")
    out=[]
    for p in priors:
        p={"m0":0.,"kappa0":1.,"a0":2.,"b0":.1}|p
        if set(p)!={"m0","kappa0","a0","b0"} or not np.isfinite(list(p.values())).all() or min(p["kappa0"],p["a0"],p["b0"])<=0:
            raise ValueError("Invalid predictive prior")
        out.append(p)
    return out

def normalize_models(models,priors,n,max_dimension):
    if models is None:models=[{"priors":priors,"weight":1.}]
    if not isinstance(models,list) or not models:raise ValueError("Nonempty predictive model list")
    result=[];chol=[];weights=[]
    for m in models:
        if set(m)-{"priors","weight","correlation"}:raise ValueError("Unknown predictive model fields")
        p=normalize_priors(m.get("priors",priors),n)
        w=float(m.get("weight",1.))
        if not np.isfinite(w) or w<=0:raise ValueError("Positive model prior weight")
        C=m.get("correlation")
        L=None
        if C is not None:
            C=np.asarray(C,float)
            if (C.ndim!=2 or C.shape[0]!=C.shape[1] or not 1<=len(C)<=max_dimension
                or not np.isfinite(C).all() or not np.allclose(C,C.T) or not np.allclose(np.diag(C),1)):
                raise ValueError("Invalid fixed copula correlation")
            L=np.linalg.cholesky(C);C=C.tolist()
        result.append({"priors":p,"weight":w,"correlation":C});chol.append(L);weights.append(w)
    w=np.log(weights);return result,chol,w-logsumexp(w)

def predictive(x,stats,priors,L=None):
    logpdf=sum(nig_predictive(v,s,**p) for v,s,p in zip(x,stats,priors))
    if L is None:return float(logpdf)
    z=[]
    for v,s,p in zip(x,stats,priors):
        n=s.n;k=p["kappa0"]+n;m=(p["kappa0"]*p["m0"]+n*s.mean)/k;a=p["a0"]+n/2
        b=p["b0"]+s.m2/2+p["kappa0"]*n*(s.mean-p["m0"])**2/(2*k)
        scale=np.sqrt(b*(k+1)/(a*k));u=(v-m)/scale
        # Use the smaller tail in log space to avoid rounding a CDF to one.
        z.extend(np.where(u<=0,ndtri_exp(t.logcdf(u,2*a)),-ndtri_exp(t.logsf(u,2*a))))
    z=np.array(z)
    if z.shape!=(len(L),) or not np.isfinite(z).all():raise ValueError("Copula dimension or tail failure")
    from scipy.linalg import solve_triangular
    q=solve_triangular(L,z,lower=True)
    out=logpdf-np.log(np.diag(L)).sum()-.5*(q@q-z@z)
    if not np.isfinite(out):raise FloatingPointError("Nonfinite copula predictive")
    return float(out)
