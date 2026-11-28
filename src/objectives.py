"""Auxiliary objectives; no true class labels."""
def consistency(a,b):
    import torch
    return 1-torch.nn.functional.cosine_similarity(a.flatten(1),b.flatten(1),dim=-1)

def reconstruction(output,target):
    return (output-target).flatten(1).square().mean(1)

def entropy(logits):
    logp=logits.log_softmax(-1)
    return -(logp.exp()*logp).sum(-1)

def uniform_kl(logits):
    import math
    return math.log(logits.shape[-1])-entropy(logits)

def contrastive(a,b,negatives,temperature=.1):
    import torch
    if temperature<=0: raise ValueError("temperature must be positive")
    a,b=torch.nn.functional.normalize(a,dim=-1),torch.nn.functional.normalize(b,dim=-1)
    negatives=torch.nn.functional.normalize(negatives,dim=-1)
    logits=torch.cat([(a*b).sum(-1,keepdim=True),a@negatives.T],dim=1)/temperature
    return -logits.log_softmax(-1)[:,0]
