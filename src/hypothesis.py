"""Hypothesis tests as diagnostics, not automatic distances or proof of equivalence."""
import numpy as np
from scipy import stats

def two_sample(name,a,b,**params):
    a,b=np.asarray(a),np.asarray(b)
    if not len(a) or not len(b): raise ValueError("Empty sample")
    methods={"welch":lambda x,y,**p:stats.ttest_ind(x,y,equal_var=False,**p),
        "student":stats.ttest_ind,"paired_t":stats.ttest_rel,"mann_whitney":stats.mannwhitneyu,
        "wilcoxon":stats.wilcoxon,"brunner_munzel":stats.brunnermunzel,
        "levene":stats.levene,"bartlett":stats.bartlett,"fligner":stats.fligner,
        "ks":stats.ks_2samp,"cramer_von_mises":stats.cramervonmises_2samp,
        "anderson_darling":lambda x,y,**p:stats.anderson_ksamp([x,y],**p)}
    if name not in methods: raise ValueError("Unknown test")
    result=methods[name](a,b,**params)
    return {"statistic":float(result.statistic),"pvalue":float(result.pvalue)}

def holm(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or np.any((p<0)|(p>1)) or not np.isfinite(p).all(): raise ValueError("Invalid p-values")
    order=np.argsort(p); adjusted=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order])
    out=np.empty_like(p); out[order]=np.minimum(adjusted,1)
    return out

def bh(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or np.any((p<0)|(p>1)) or not np.isfinite(p).all(): raise ValueError("Invalid p-values")
    order=np.argsort(p)
    adjusted=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty_like(p);out[order]=np.minimum(adjusted,1)
    return out

def permutation_test(a,b,statistic,repeats=999,seed=0):
    a,b=np.asarray(a),np.asarray(b)
    if repeats<1 or not len(a) or not len(b): raise ValueError("Invalid test")
    pool=np.concatenate([a,b]); rng=np.random.default_rng(seed)
    observed=float(statistic(a,b)); count=0
    for _ in range(repeats):
        idx=rng.permutation(len(pool)); count+=statistic(pool[idx[:len(a)]],pool[idx[len(a):]])>=observed
    return {"statistic":observed,"pvalue":(count+1)/(repeats+1)}
