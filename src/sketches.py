"""Bounded numerical streaming summaries with explicit approximation contracts."""
import hashlib
import numpy as np

class CountMin:
    """Count-Min frequency sketch for nonnegative integer increments.

    Stable independent seeded BLAKE2 hashes, no Python hash randomization.
    The usual probabilistic error guarantee assumes appropriate independent
    hash functions; this implementation reports estimates, not certified bounds.
    """
    def __init__(self,width=1024,depth=5,seed=42,max_state_bytes=16777216):
        if min(width,depth)<1 or not 0<=seed<2**64 or 128+8*width*depth>max_state_bytes:
            raise ValueError("Invalid sketch dimensions/budget")
        self.width=width;self.depth=depth;self.seed=seed;self.max_state_bytes=max_state_bytes
        self.table=np.zeros((depth,width),dtype=np.uint64);self.total=0
    def _indices(self,key):
        if isinstance(key,str):data=b"s:"+key.encode()
        elif isinstance(key,(int,np.integer)):data=b"i:"+str(int(key)).encode()
        else:raise ValueError("CountMin supports string/integer keys")
        for i in range(self.depth):
            h=hashlib.blake2b(data,digest_size=8,key=self.seed.to_bytes(8,"little")+i.to_bytes(8,"little")).digest()
            yield i,int.from_bytes(h,"little")%self.width
    def nbytes(self):return 128+self.table.nbytes
    def update(self,key,weight=1):
        if not isinstance(weight,(int,np.integer)) or weight<0 or self.total+int(weight)>np.iinfo(np.uint64).max:raise ValueError("Invalid count/overflow")
        for i,j in self._indices(key):self.table[i,j]+=np.uint64(weight)
        self.total+=int(weight)
    def estimate(self,key):return min(int(self.table[i,j]) for i,j in self._indices(key))
    def merge(self,other):
        if (self.width,self.depth,self.seed)!=(other.width,other.depth,other.seed):raise ValueError("Incompatible sketch")
        if self.total+other.total>np.iinfo(np.uint64).max:raise OverflowError("Count overflow")
        self.table+=other.table;self.total+=other.total
    def snapshot(self):
        return {"width":self.width,"depth":self.depth,"seed":self.seed,"max_state_bytes":self.max_state_bytes,"total":self.total,"table":self.table.tolist()}
    @classmethod
    def restore(cls,s):
        m=cls(s["width"],s["depth"],s["seed"],s["max_state_bytes"]);m.total=s["total"]
        a=np.array(s["table"],dtype=np.uint64)
        if a.shape!=m.table.shape:raise ValueError("Invalid checkpoint shape")
        m.table=a;return m

class CompactorQuantiles:
    """Fixed-capacity randomized level compactor, not optimized KLL.

    Each retained value at level j has integer weight 2**j. On overflow
    compact an even sorted block using random parity, preserving total mass.
    Capacity and maximum levels give a numeric bound; fail before overflow.
    """
    def __init__(self,capacity=64,max_levels=24,seed=42):
        if capacity<2 or capacity%2 or max_levels<1:raise ValueError("Even capacity and positive levels")
        self.capacity=capacity;self.max_levels=max_levels;self.seed=seed;self.n=0;self.compactions=0
        self.levels=[[] for _ in range(max_levels)]
    def nbytes(self):return 128+64*self.max_levels+8*sum(map(len,self.levels))
    def update(self,x):
        x=float(x)
        if not np.isfinite(x):raise ValueError("Finite sample required")
        # At most capacity entries per level; the highest level may not overflow.
        if self.n>=self.capacity*(2**self.max_levels-1):raise MemoryError("Compactor capacity exhausted")
        # Transactional copy: if the actual compaction path reaches the highest
        # full level, leave persistent state unchanged.
        levels=[list(v) for v in self.levels];count=self.compactions
        levels[0].append(x)
        for j in range(self.max_levels):
            if len(levels[j])<=self.capacity:break
            if j+1==self.max_levels:raise MemoryError("Compactor top level exhausted")
            z=sorted(levels[j]);left=z[-1:] if len(z)%2 else []
            if left:z=z[:-1]
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,count]))
            parity=int(rng.integers(2));count+=1
            levels[j]=left;levels[j+1].extend(z[parity::2])
        self.levels=levels;self.compactions=count;self.n+=1
        assert self.mass()==self.n
    def mass(self):return sum(len(v)*(2**j) for j,v in enumerate(self.levels))
    def quantile(self,q):
        if not 0<=q<=1 or not self.n:raise ValueError("Nonempty summary and q in [0,1]")
        values=np.concatenate([np.array(v,float) for v in self.levels])
        w=np.concatenate([np.full(len(v),2**j,dtype=np.int64) for j,v in enumerate(self.levels)])
        idx=np.argsort(values,kind="stable")
        rank=q*(self.n-1)+1
        j=min(len(idx)-1,int(np.searchsorted(np.cumsum(w[idx]),rank,side="left")))
        return float(values[idx[j]])
    def snapshot(self):
        return {"capacity":self.capacity,"max_levels":self.max_levels,"seed":self.seed,"n":self.n,"compactions":self.compactions,"levels":self.levels}
    @classmethod
    def restore(cls,s):
        m=cls(s["capacity"],s["max_levels"],s["seed"]);m.n=s["n"];m.compactions=s["compactions"]
        m.levels=[list(v) for v in s["levels"]]
        if len(m.levels)!=m.max_levels or any(len(v)>m.capacity for v in m.levels) or m.mass()!=m.n:
            raise ValueError("Invalid compactor checkpoint")
        return m

def compact_quantiles(x,q=(.1,.5,.9),capacity=64,max_levels=24,seed=42):
    from .utils import vector
    m=CompactorQuantiles(capacity,max_levels,seed)
    for v in vector(x):m.update(v)
    return np.array([m.quantile(v) for v in q])
