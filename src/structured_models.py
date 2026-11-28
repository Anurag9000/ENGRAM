"""Small structured reconstruction encoders with explicit within-row geometry.

Each input is a fixed-length vector or flattened image; sequence/node grouping
is declared by the user and is not the order of the entire continual stream.
Models are trained on an independent unlabeled training matrix, then frozen.
"""
import numpy as np
from .generative_models import GenerativeEncoder,tensor_hash

MODES=("rnn","gnn","moe","neural_ode","spiking","ensemble")
SOURCES={k:{"embedding":"vector","auxiliary_loss":"vector","input_gradient":"vector","reconstruction_residual":"vector"} for k in MODES}
SOURCES["rnn"].update(rnn_hidden="empirical_set",lstm_gate="empirical_set",gate_route="empirical_set")
SOURCES["gnn"].update(gnn_message="empirical_set")
SOURCES["moe"].update(moe_route="vector",gate_route="vector")
SOURCES["spiking"].update(spike_train="empirical_set")
SOURCES["ensemble"].update(ensemble_disagreement="vector")

def architecture(spec):
    k=spec["id"];d=spec["input_dim"];h=spec.get("hidden",64);z=spec.get("latent",16)
    if k not in MODES or any(not isinstance(v,int) or v<1 for v in (d,h,z)) or d>4096 or h>512 or z>512:raise ValueError("Invalid structured model")
    if k in ("rnn","gnn","spiking"):
        n=spec.get("positions",4)
        if not isinstance(n,int) or not 2<=n<=256 or d%n:raise ValueError("Declare equal-width ordered positions or graph nodes")
    if k=="moe" and not 2<=spec.get("experts",4)<=16:raise ValueError("Invalid experts")
    if k=="ensemble" and not 2<=spec.get("members",4)<=16:raise ValueError("Invalid ensemble")
    if k=="neural_ode" and (not 1<=spec.get("steps",8)<=64 or spec.get("duration",1.)<=0):raise ValueError("Invalid integration horizon")
    return k,d,h,z

def build(spec):
    import torch
    from torch import nn
    k,d,h,z=architecture(spec)
    def mlp(a,b):return nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Linear(h,b))
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            if k in ("rnn","gnn","spiking"):
                self.n=spec.get("positions",4);self.width=d//self.n
            if k=="rnn":
                self.cell=nn.LSTMCell(self.width,h);self.readout=nn.Linear(h,z)
            elif k=="gnn":
                A=np.asarray(spec.get("adjacency"),float)
                if A.shape!=(self.n,self.n) or not np.isfinite(A).all() or np.any(A<0) or not np.allclose(A,A.T):raise ValueError("Explicit finite symmetric nonnegative graph adjacency required")
                A=A+np.eye(self.n);deg=A.sum(1);A=A/np.sqrt(deg[:,None]*deg[None,:])
                self.register_buffer("adjacency",torch.as_tensor(A,dtype=torch.float32))
                self.input=nn.Linear(self.width,h);self.message=nn.Linear(h,h);self.readout=nn.Linear(h,z)
            elif k=="moe":
                self.experts=nn.ModuleList([mlp(d,z) for _ in range(spec.get("experts",4))]);self.gate=nn.Linear(d,len(self.experts))
            elif k=="neural_ode":
                self.input=nn.Linear(d,z);self.field=mlp(z,z)
            elif k=="spiking":
                self.current=nn.Linear(self.width,h);self.readout=nn.Linear(h,z)
                self.decay=spec.get("decay",.8);self.threshold=spec.get("threshold",1.)
                if not 0<=self.decay<1 or self.threshold<=0:raise ValueError("Invalid LIF dynamics")
            else:
                self.members=nn.ModuleList([mlp(d,z) for _ in range(spec.get("members",4))])
            if k=="ensemble":
                self.decoders=nn.ModuleList([mlp(z,d) for _ in self.members])
            else:self.decoder=mlp(z,d)
        def forward(self,x):
            out={}
            if k=="rnn":
                H=x.new_zeros((len(x),h));C=H.clone();states=[];gates=[]
                for v in x.reshape(len(x),self.n,self.width).unbind(1):
                    q=torch.nn.functional.linear(v,self.cell.weight_ih,self.cell.bias_ih)+torch.nn.functional.linear(H,self.cell.weight_hh,self.cell.bias_hh)
                    i,f,g,o=q.chunk(4,1);i,f,o=i.sigmoid(),f.sigmoid(),o.sigmoid();g=g.tanh()
                    C=f*C+i*g;H=o*C.tanh();states.append(H);gates.append(torch.cat([i,f,g,o],1))
                out["rnn_hidden"]=torch.stack(states,1);out["lstm_gate"]=torch.stack(gates,1);out["gate_route"]=out["lstm_gate"]
                embedding=self.readout(H)
            elif k=="gnn":
                a=torch.nn.functional.silu(self.input(x.reshape(len(x),self.n,self.width)))
                message=self.adjacency@self.message(a);out["gnn_message"]=message
                embedding=self.readout(torch.nn.functional.silu(a+message).mean(1))
            elif k=="moe":
                route=self.gate(x).softmax(1);values=torch.stack([m(x) for m in self.experts],1)
                out["moe_route"]=route;out["gate_route"]=route;embedding=(route[:,:,None]*values).sum(1)
            elif k=="neural_ode":
                embedding=self.input(x);dt=spec.get("duration",1.)/spec.get("steps",8)
                for _ in range(spec.get("steps",8)):
                    a=self.field(embedding);b=self.field(embedding+dt*a/2);c=self.field(embedding+dt*b/2);e=self.field(embedding+dt*c)
                    embedding=embedding+dt*(a+2*b+2*c+e)/6
            elif k=="spiking":
                v=x.new_zeros((len(x),h));spikes=[]
                for a in x.reshape(len(x),self.n,self.width).unbind(1):
                    v=self.decay*v+self.current(a)
                    hard=(v>=self.threshold).to(v.dtype);soft=torch.sigmoid(5*(v-self.threshold))
                    s=hard+soft-soft.detach()  # surrogate gradient only
                    v=v-hard.detach()*self.threshold;spikes.append(s)
                out["spike_train"]=torch.stack(spikes,1);embedding=self.readout(out["spike_train"].mean(1))
            else:
                a=torch.stack([m(x) for m in self.members],1);embedding=a.mean(1)
                # Disagreement in common reconstruction space, not arbitrary
                # independently oriented latent feature coordinates.
                decoded=torch.stack([m(a[:,i]) for i,m in enumerate(self.decoders)],1)
                out["ensemble_disagreement"]=decoded.var(1,unbiased=False)
                out["member_reconstruction"]=decoded
            out["embedding"]=embedding
            residual=out["member_reconstruction"].mean(1)-x if k=="ensemble" else self.decoder(embedding)-x
            out["reconstruction_residual"]=residual
            out["auxiliary_loss"]=(out["member_reconstruction"]-x[:,None,:]).square().mean((1,2)) if k=="ensemble" else residual.square().mean(1)
            return out
    return Model()

def fit_structured(spec,x,epochs=10,batch_size=64,lr=.001,seed=42,device="cpu",max_rows=50000):
    import torch
    k,d,_,_=architecture(spec);a=np.asarray(x,float)
    if a.ndim!=2 or a.shape[1]!=d or not 1<=len(a)<=max_rows or not np.isfinite(a).all() or min(epochs,batch_size)<1 or lr<=0:raise ValueError("Invalid independent training matrix")
    torch.manual_seed(seed);m=build(spec).to(device);opt=torch.optim.Adam(m.parameters(),lr=lr)
    a=torch.as_tensor(a,dtype=torch.float32,device=device);rng=np.random.default_rng(seed);trace=[]
    for _ in range(epochs):
        losses=[]
        for idx in np.array_split(rng.permutation(len(a)),int(np.ceil(len(a)/batch_size))):
            b=a[idx];out=m(b)
            if k=="ensemble":
                # Independent bootstrap draws from each minibatch. Distinct
                # members get distinct reconstruction updates.
                loss=0.
                for i,(enc,dec) in enumerate(zip(m.members,m.decoders)):
                    boot=b[rng.integers(len(b),size=len(b))];loss=loss+(dec(enc(boot))-boot).square().mean()/len(m.members)
            else:loss=out["auxiliary_loss"].mean()
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        if not np.isfinite(losses).all():raise FloatingPointError("Nonfinite structured loss")
        trace.append(float(np.mean(losses)))
    return m.eval(),trace

class StructuredEncoder(GenerativeEncoder):
    def __init__(self,spec,device="cpu"):
        import torch
        self.spec=dict(spec);self.kind,self.d,_,self.z=architecture(spec)
        if not spec.get("provenance") or not spec.get("checkpoint"):raise ValueError("Checkpoint provenance required")
        self.weight_hash=tensor_hash(spec["checkpoint"])
        if self.weight_hash!=spec.get("sha256"):raise ValueError("Checkpoint hash mismatch")
        self.model=build(spec);state=torch.load(spec["checkpoint"],map_location="cpu",weights_only=True)
        if not isinstance(state,dict) or not all(torch.is_tensor(v) for v in state.values()):raise ValueError("Plain tensor checkpoint required")
        self.model.load_state_dict(state);self.model.to(device).eval();self.device=device
        for p in self.model.parameters():p.requires_grad_(False)
    def outputs(self,x,spec):return self.model(x)
    def probe(self,x,spec):
        import torch
        source=spec["source"];kind=SOURCES[self.kind].get(source)
        if kind is None:raise ValueError("Unsupported structured probe")
        a=self.preprocess(np.asarray(x)[None])
        if source=="input_gradient":
            a=a.detach().requires_grad_(True);z=torch.autograd.grad(self.outputs(a,spec)["auxiliary_loss"].sum(),a)[0]
        else:
            with torch.no_grad():z=self.outputs(a,spec)[source]
        z=z.detach().cpu().numpy()[0]
        if kind=="empirical_set":return z,"declared_positions"
        return z.ravel(),""
