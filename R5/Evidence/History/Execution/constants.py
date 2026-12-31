"""Training-only constants for controlled comparison and verified use.
Only immutable inputs may be shared. Tensor construction and evaluation order in
the learned maps are unchanged. Each model has its own bounded caches.
"""
import functools, types, inspect, hashlib, textwrap
from collections import Counter
import torch
from ctmcot import dynamics, model
def phase_module():
    src=inspect.getsource(dynamics.Dynamics.forward)
    key='h.new_tensor([math.sin(t), math.cos(t)])'
    assert src.count(key)==1
    src=textwrap.dedent(src.replace(key,'self._fixed_phase(h,t)'))
    d=vars(dynamics).copy()
    exec(compile(src,'<isolated-fixed-phase>','exec'),d)
    return d['forward']
def nll_module():
    src=inspect.getsource(model.CTMCoT.nll)
    key='torch.tensor(ids, device=prefix.device)'
    assert src.count(key)==1
    d=vars(model).copy()
    exec(compile(textwrap.dedent(src.replace(key,'self._index(tuple(ids),prefix.device)')),'<isolated-nll>','exec'),d)
    return d['nll']
class Constants:
 def __init__(self,m):
    self.m=m
    self.raw=(m.dynamics.forward,m.nll,m.backbone.tokens)
    self.stats=Counter()
    @functools.lru_cache(128)
    def phase(t,device,dtype):
        import math
        self.stats['phase_miss']+=1
        return torch.tensor([math.sin(t),math.cos(t)],device=device,dtype=dtype)
    def fixed(h,t):
        self.stats['phase']+=1
        return phase(t,h.device,h.dtype)
    @functools.lru_cache(32768)
    def index(ids,device):
        self.stats['index_miss']+=1
        return torch.tensor(ids,device=device,dtype=torch.long)
    def indices(ids,device):
        self.stats['index']+=1
        return index(ids,device)
    b=m.backbone
    def tokens(items):
        if not m.training:return self.raw[2](items)
        w=b.lm.get_input_embeddings() if hasattr(b,'lm') else b.words
        return w(indices(tuple(items),w.weight.device))
    dyn=phase_module()
    nll=nll_module()
    def forward(mm,*args,**kw):
        if not m.training:return self.raw[0](*args,**kw)
        return dyn(mm,*args,**kw)
    def loss(mm,*args,**kw):
        if not m.training:return self.raw[1](*args,**kw)
        return nll(mm,*args,**kw)
    m.dynamics._fixed_phase=fixed
    m._index=indices
    m.dynamics.forward=types.MethodType(forward,m.dynamics)
    m.nll=types.MethodType(loss,m)
    b.tokens=tokens
    self.cache=(phase,index)
 def remove(self):
    m=self.m
    m.dynamics.forward,m.nll,m.backbone.tokens=self.raw
    del m.dynamics._fixed_phase,m._index
    for k in self.cache:k.cache_clear()
