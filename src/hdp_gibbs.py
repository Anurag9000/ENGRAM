"""Collapsed Chinese restaurant franchise Gibbs sampler on fixed index groups.

Groups are explicitly consecutive equal-length windows, not task/domain IDs.
Offline all-past inference, proper NIG emissions, two Gibbs conditionals:
customer-to-table/dish and table-to-dish. Full posterior mixing is not
guaranteed. Repeated recomputation is bounded by sample/dimension caps.
"""
import numpy as np
from scipy.special import logsumexp
from .collapsed_partition import moments,marginal
from .mixtures import nig_predictive

def _draw(logw,rng):
    q=np.asarray(logw,float);p=np.exp(q-logsumexp(q))
    return int(rng.choice(len(p),p=p/p.sum()))

def fit_hdp(x,group_size=16,alpha=1.,gamma=1.,sweeps=20,m0=0.,kappa0=1.,a0=2.,b0=1.,
            seed=42,max_samples=512,max_dimension=64):
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=len(x)<=max_samples or not 1<=x.shape[1]<=max_dimension or not np.isfinite(x).all() or min(group_size,sweeps)<1 or min(alpha,gamma,kappa0,a0,b0)<=0:
        raise ValueError("Invalid offline HDP configuration")
    n,d=x.shape;groups=np.arange(n)//group_size
    prior=dict(m0=m0,kappa0=kappa0,a0=a0,b0=b0)
    rng=np.random.default_rng(seed)
    # Each table belongs to exactly one observed index window. A shared
    # global dish may occur at multiple tables in the same or different group.
    table=groups.copy()
    dish={int(t):0 for t in np.unique(table)}
    next_table=len(dish);next_dish=1
    trace=[]
    def info(exclude=None):
        occupied={}
        for t,k in dish.items():
            if t!=exclude:occupied.setdefault(k,[]).append(t)
        result={}
        for k,ts in occupied.items():
            ids=np.flatnonzero(np.isin(table,ts))
            result[k]=(len(ts),moments(x[ids],d))
        return result
    empty=moments(x[:0],d)
    for _ in range(sweeps):
        # Customer seating conditional, including all existing global dishes
        # when opening a new table, and a genuinely new global dish.
        for i in rng.permutation(n):
            old=int(table[i]);table[i]=-1
            if not np.any(table==old):dish.pop(old)
            g=groups[i];stats=info()
            local=sorted(int(t) for t in np.unique(table[groups==g]) if t>=0)
            choices=[("existing",t) for t in local]
            scores=[np.log(np.count_nonzero(table==t))+nig_predictive(x[i],stats[dish[t]][1],**prior) for t in local]
            total=len(dish)+gamma
            for k,(m,s) in sorted(stats.items()):
                choices.append(("new_table",k))
                scores.append(np.log(alpha*m/total)+nig_predictive(x[i],s,**prior))
            choices.append(("new_dish",None))
            scores.append(np.log(alpha*gamma/total)+nig_predictive(x[i],empty,**prior))
            kind,k=choices[_draw(scores,rng)]
            if kind=="existing":table[i]=k
            else:
                if kind=="new_dish":k=next_dish;next_dish+=1
                table[i]=next_table;dish[next_table]=k;next_table+=1
        # Table dish conditional removes every customer at that table before
        # integrating the shared emission; use marginal likelihood ratios.
        for t in rng.permutation(sorted(dish)):
            t=int(t);ids=np.flatnonzero(table==t);stats=info(exclude=t)
            ks=sorted(stats);q=[]
            for k in ks:
                mass,s=stats[k]
                combined=moments(x[np.isin(table,[u for u,v in dish.items() if v==k and u!=t]+[t])],d)
                q.append(np.log(mass)+marginal(combined,**prior)-marginal(s,**prior))
            q.append(np.log(gamma)+marginal(moments(x[ids],d),**prior))
            j=_draw(q,rng)
            if j==len(ks):dish[t]=next_dish;next_dish+=1
            else:dish[t]=ks[j]
        trace.append({"tables":len(dish),"dishes":len(set(dish.values()))})
    global_ids=np.array([dish[int(t)] for t in table])
    _,labels=np.unique(global_ids,return_inverse=True)
    return {"labels":labels,"table":table,"table_dishes":dish,"groups":groups,"trace":trace,
            "note":"One final collapsed posterior sample; fixed index-window groups; offline"}

def hdp_window_gibbs(x,**params):return fit_hdp(x,**params)["labels"]
