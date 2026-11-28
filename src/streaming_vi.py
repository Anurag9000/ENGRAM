"""Streaming variational Bayes for diagonal-NIG DP mixtures.

At each observation, the previous mean-field posterior is the cavity prior.
Optimize local categorical responsibilities and updated global NIG/Beta
factors by coordinate ascent on the streaming variational objective. Old
observations are not revisited. The adaptive-support variant represents the
infinite remainder by one residual factor, promoting it when sufficiently
supported; this is an explicit tail approximation, not exact infinite VI.
"""
import numpy as np
from scipy.special import digamma,logsumexp,gammaln,betaln,xlogy
from .utils import vector
from .variational import Factor

class StreamingVI:
    MODES=("streaming_variational","truncation_free_variational")
    def __init__(self,mode="streaming_variational",truncation=None,alpha=1.,m0=0.,
                 kappa0=1.,a0=2.,b0=1.,activation_mass=.1,tail_mass_threshold=.5,
                 max_iterations=30,tolerance=1e-7,max_components=None,max_state_bytes=268435456):
        values=np.array([alpha,m0,kappa0,a0,b0,activation_mass,tail_mass_threshold,tolerance],float)
        if (mode not in self.MODES or not np.isfinite(values).all() or min(alpha,kappa0,a0,b0,tail_mass_threshold,tolerance)<=0
            or activation_mass<=0 or max_iterations<1 or max_state_bytes<256
            or max_components is not None and max_components<1):
            raise ValueError("Invalid streaming VI configuration")
        if mode=="streaming_variational":
            if truncation is None:truncation=16
            if not isinstance(truncation,int) or truncation<2:raise ValueError("Fixed VI needs truncation >=2")
            if max_components is not None:raise ValueError("Use truncation as the fixed capacity")
        elif truncation is not None:raise ValueError("Adaptive support has no preallocated truncation")
        self.params=dict(mode=mode,truncation=truncation,alpha=alpha,m0=m0,kappa0=kappa0,a0=a0,b0=b0,
                         activation_mass=activation_mass,tail_mass_threshold=tail_mass_threshold,
                         max_iterations=max_iterations,tolerance=tolerance,max_components=max_components,
                         max_state_bytes=max_state_bytes)
        self.factors=[];self.time=0;self.dimension=None;self.rejected=0
    @property
    def adaptive(self):return self.params["mode"]=="truncation_free_variational"
    @property
    def components(self):
        factors=self.factors[:-1] if self.adaptive else self.factors
        return [c for c in factors if c.mass>=self.params["activation_mass"]]
    def nbytes(self):return 256+sum(c.nbytes() for c in self.factors)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def _empty(self,j,d):return Factor(j,0.,np.zeros(d),np.zeros(d))
    def _initial(self,d):
        count=1 if self.adaptive else self.params["truncation"]
        if 256+count*(128+16*d)>self.params["max_state_bytes"]:raise MemoryError("VI capacity exceeds byte budget")
        return [self._empty(j,d) for j in range(count)]
    def _nig(self,factors):
        p=self.params;n=np.array([c.mass for c in factors])[:,None]
        mean=np.stack([c.mean for c in factors]);m2=np.stack([c.m2 for c in factors])
        k=p["kappa0"]+n
        m=(p["kappa0"]*p["m0"]+n*mean)/k
        a=p["a0"]+n/2
        b=p["b0"]+m2/2+p["kappa0"]*n*(mean-p["m0"])**2/(2*k)
        return k,m,a,b
    def _sticks(self,factors):
        n=np.array([c.mass for c in factors])
        return 1+n[:-1],self.params["alpha"]+np.cumsum(n[:0:-1])[::-1]
    def _scores(self,x,factors):
        k,m,a,b=self._nig(factors);v,w=self._sticks(factors)
        logs=np.r_[digamma(v)-digamma(v+w),0.]+np.r_[0.,np.cumsum(digamma(w)-digamma(v+w))]
        ll=.5*np.sum(digamma(a)[None,:,:]-np.log(b)[None,:,:]-np.log(2*np.pi)-1/k[None,:,:]
            -(a/b)[None,:,:]*(x[:,None,:]-m[None,:,:])**2,axis=2)
        scores=ll+logs[None,:]
        if not np.isfinite(scores).all():raise FloatingPointError("Nonfinite variational scores")
        return scores
    @staticmethod
    def _soft(scores):return np.exp(scores-logsumexp(scores,axis=1,keepdims=True))
    def _updated(self,cavity,x,r):
        factors=[Factor(c.id,c.mass,c.mean.copy(),c.m2.copy()) for c in cavity]
        for row,prob in zip(x,r):
            for c,w in zip(factors,prob):c.add(row,float(w))
        for c in factors:c.m2=np.maximum(c.m2,0.)
        return factors
    def _kl(self,q,p):
        k,m,a,b=self._nig(q);k0,m0,a0,b0=self._nig(p)
        ig=a0*np.log(b/b0)+gammaln(a0)-gammaln(a)+(a-a0)*digamma(a)+a*(b0/b-1)
        normal=.5*(np.log(k/k0)+k0/k-1+k0*(m-m0)**2*a/b)
        v,w=self._sticks(q);v0,w0=self._sticks(p)
        beta=betaln(v0,w0)-betaln(v,w)+(v-v0)*digamma(v)+(w-w0)*digamma(w)+(v0+w0-v-w)*digamma(v+w)
        return float(np.sum(ig+normal)+np.sum(beta))
    def coordinate_update(self,x,cavity):
        x=np.asarray(x,float)
        if x.ndim!=2 or not len(x) or not np.isfinite(x).all():raise ValueError("Finite minibatch required")
        r=self._soft(self._scores(x,cavity));trace=[];converged=False
        for _ in range(self.params["max_iterations"]):
            q=self._updated(cavity,x,r);scores=self._scores(x,q)
            # Exact local objective for this finite mean-field family:
            # E log p(x,z|theta) - E log q(z) - KL(q(theta)||q_old(theta)).
            elbo=float(np.sum(r*scores-xlogy(r,r))-self._kl(q,cavity))
            if not np.isfinite(elbo):raise FloatingPointError("Nonfinite streaming ELBO")
            if trace and elbo<trace[-1]-1e-7*(1+abs(trace[-1])):
                raise FloatingPointError("Coordinate objective decreased")
            trace.append(elbo)
            new=self._soft(scores)
            if np.max(np.abs(new-r))<=self.params["tolerance"]:converged=True;break
            if len(trace)<self.params["max_iterations"]:r=new
        return q,r,trace,converged
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.factors:return dict(id=None,new=True,score=None,probabilities=None)
        scores=self._scores(x[None,:],self.factors)[0]
        active=np.array([c.id in {v.id for v in self.components} for c in self.factors])
        if not allow_new:
            if not active.any():return dict(id=None,new=True,score=None,probabilities=None)
            scores[~active]=-np.inf
        r=self._soft(scores[None,:])[0];j=int(np.argmax(r))
        return dict(id=None if self.adaptive and j==len(r)-1 else self.factors[j].id,
                    new=bool(not active[j]),score=float(-np.log(max(r[j],1e-300))),
                    probabilities={str(c.id):float(v) for c,v,a in zip(self.factors,r,active) if a},
                    residual_probability=float(r[-1]) if self.adaptive and allow_new else 0.)
    def observe(self,x,assignment=None):
        x=self.prepare(x);cavity=self.factors or self._initial(len(x));old={c.id for c in self.components}
        q,r,trace,converged=self.coordinate_update(x[None,:],cavity)
        j=int(np.argmax(r[0]));promoted=False;blocked=False
        if self.adaptive and q[-1].mass>=self.params["tail_mass_threshold"]:
            cap=self.params["max_components"]
            needed=256+sum(c.nbytes() for c in q)+q[-1].nbytes()
            if (cap is None or len(q)<=cap) and needed<=self.params["max_state_bytes"]:
                q.append(self._empty(len(q),len(x)));promoted=True
            else:blocked=True
        self.factors=q;self.dimension=len(x);self.time+=1
        born=sorted({c.id for c in self.components}-old)
        self.rejected+=int(blocked)
        mass=sum(c.mass for c in self.factors)
        if not np.isclose(mass,self.time,rtol=1e-9,atol=1e-9):raise AssertionError("Variational mass conservation")
        assert self.nbytes()<=self.params["max_state_bytes"]
        return dict(kind="birth" if born else "reinforce",id=None if self.adaptive and j==len(q)-1 else q[j].id,
                    activated=born,elbo_trace=trace,converged=converged,tail_promoted=promoted,tail_growth_blocked=blocked,
                    residual_mass=float(q[-1].mass) if self.adaptive else 0.)
    def snapshot(self):
        return dict(params=dict(self.params),time=self.time,dimension=self.dimension,rejected=self.rejected,
                    factors=[dict(id=c.id,mass=c.mass,mean=c.mean.tolist(),m2=c.m2.tolist()) for c in self.factors])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected"):setattr(m,k,s[k])
        m.factors=[Factor(c["id"],c["mass"],vector(c["mean"]),vector(c["m2"])) for c in s["factors"]]
        if (m.nbytes()>m.params["max_state_bytes"] or not np.isclose(sum(c.mass for c in m.factors),m.time)
            or any(c.mass<0 or np.any(c.m2<0) or len(c.mean)!=m.dimension or len(c.m2)!=m.dimension for c in m.factors)):
            raise ValueError("Invalid streaming VI checkpoint")
        return m
