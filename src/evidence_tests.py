"""Finite-sample testing utilities. Assumptions are explicit and tests do
not directly authorize a birth/merge/split or establish equivalence."""
import numpy as np
from scipy import stats
from .utils import vector

def _result(stat,p,assumption):
    if not np.isfinite(stat) or not np.isfinite(p):raise ValueError("Undefined test statistic")
    return {"statistic":float(stat),"pvalue":float(p),"assumption":assumption}

def sign_test(a,b=None,null=0.):
    a=vector(a)
    if b is not None:
        b=vector(b)
        if a.shape!=b.shape:raise ValueError("Paired differences required")
        a=a-b
    z=a-null;n=int(np.count_nonzero(z));k=int(np.count_nonzero(z>0))
    if not n:raise ValueError("No nonzero differences")
    return _result(k,stats.binomtest(k,n,.5).pvalue,"Independent differences, symmetric sign null")

def variance_ratio(a,b):
    a,b=vector(a),vector(b)
    if min(len(a),len(b))<2 or min(a.var(),b.var())<=0:raise ValueError("Nonzero sample variances")
    f=a.var(ddof=1)/b.var(ddof=1);p=2*min(stats.f.cdf(f,len(a)-1,len(b)-1),stats.f.sf(f,len(a)-1,len(b)-1))
    return _result(f,min(1,p),"Independent Gaussian samples")

def z_mean(x,mean=0.,sigma=1.):
    x=vector(x)
    if sigma<=0:raise ValueError("Known positive population scale")
    z=(x.mean()-mean)*np.sqrt(len(x))/sigma
    return _result(z,2*stats.norm.sf(abs(z)),"Known variance iid Gaussian null (asymptotic otherwise)")

def multi_sample(*samples,method="kruskal"):
    a=[vector(x) for x in samples]
    if len(a)<2:raise ValueError("At least two groups")
    if method=="anova":r=stats.f_oneway(*a);assumption="Independent Gaussian groups, common variance"
    elif method=="kruskal":r=stats.kruskal(*a);assumption="Independent samples, exchangeability under null"
    elif method=="brown_forsythe":r=stats.levene(*a,center="median");assumption="Independent samples, approximate robust scale test"
    else:raise ValueError("Unknown group test")
    return _result(r.statistic,r.pvalue,assumption)

def contingency(table,method="pearson"):
    a=np.asarray(table)
    if a.ndim!=2 or min(a.shape)<2 or np.any(a<0) or not np.isfinite(a).all() or np.any(a!=np.floor(a)) or np.any(a.sum(0)==0) or np.any(a.sum(1)==0):raise ValueError("Integer contingency table with positive margins")
    if method=="fisher":
        if a.shape!=(2,2):raise ValueError("2x2 Fisher table")
        r=stats.fisher_exact(a);return {"statistic":None if not np.isfinite(r.statistic) else float(r.statistic),"pvalue":float(r.pvalue),"assumption":"Fixed margins"}
    if method not in ("pearson","g"):raise ValueError("Unknown contingency test")
    r=stats.chi2_contingency(a,correction=False,lambda_=None if method=="pearson" else "log-likelihood")
    return _result(r.statistic,r.pvalue,"Independent counts; adequate expected cell counts for asymptotic approximation")

def mardia(x):
    """Mardia skewness and kurtosis, asymptotic reference p-values."""
    x=np.asarray(x,float)
    if x.ndim!=2 or not np.isfinite(x).all() or len(x)<=x.shape[1]+1 or len(x)>2048:raise ValueError("Full rank sample, bounded rows")
    n,d=x.shape;z=x-x.mean(0);c=z.T@z/n
    L=np.linalg.cholesky(c);w=np.linalg.solve(L,z.T).T;g=w@w.T
    b1=float(np.mean(g**3));b2=float(np.mean(np.diag(g)**2))
    s=n*b1/6;k=(b2-d*(d+2))/np.sqrt(8*d*(d+2)/n)
    return {"skewness":b1,"kurtosis":b2,"skew_pvalue":float(stats.chi2.sf(s,d*(d+1)*(d+2)/6)),
            "kurtosis_pvalue":float(2*stats.norm.sf(abs(k))),"assumption":"iid multivariate normal, full rank, large-sample reference"}

def equivalence_welch(a,b,margin,alpha=.05):
    """TOST for mean difference inside (-margin,margin)."""
    a,b=vector(a),vector(b)
    if min(len(a),len(b))<2 or margin<=0 or not 0<alpha<.5:raise ValueError("Invalid equivalence")
    v=a.var(ddof=1)/len(a);w=b.var(ddof=1)/len(b);se=np.sqrt(v+w)
    if se<=0:raise ValueError("Degenerate standard error")
    df=(v+w)**2/(v*v/(len(a)-1)+w*w/(len(b)-1));delta=a.mean()-b.mean()
    p=max(stats.t.sf((delta+margin)/se,df),stats.t.cdf((delta-margin)/se,df))
    half=stats.t.ppf(1-alpha,df)*se
    return {"difference":float(delta),"interval":[float(delta-half),float(delta+half)],"pvalue":float(p),
            "equivalent":bool(p<alpha),"margin":margin,"assumption":"Independent samples; Welch approximation"}

def block_bootstrap_mean(x,block=8,repeats=999,confidence=.95,seed=42):
    """Circular moving-block bootstrap interval for a stationary series mean."""
    x=vector(x);n=len(x)
    if not 1<=block<=n or not 100<=repeats<=100000 or not 0<confidence<1 or n*repeats>20_000_000:raise ValueError("Invalid bootstrap cap")
    rng=np.random.default_rng(seed);samples=[]
    for _ in range(repeats):
        idx=(rng.integers(n,size=int(np.ceil(n/block)))[:,None]+np.arange(block))%n
        samples.append(x[idx.ravel()[:n]].mean())
    q=(1-confidence)/2
    return {"mean":float(x.mean()),"interval":np.quantile(samples,[q,1-q]).tolist(),"block":block,"confidence":confidence,
            "assumption":"Stationary weakly dependent series; block size controls approximation"}

def information_criteria(log_likelihood,parameters,n):
    if not np.isfinite(log_likelihood) or parameters<0 or n<1:raise ValueError("Invalid fitted likelihood")
    return {"aic":float(2*parameters-2*log_likelihood),"bic":float(np.log(n)*parameters-2*log_likelihood),
            "note":"BIC regular-model approximation; not exact mixture Bayes evidence"}

def bonferroni(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError("Invalid p-values")
    return np.minimum(1,len(p)*p)
