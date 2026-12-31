"""One immutable, evidence-bound recomputation policy shared by both Multi workers."""
from pathlib import Path
import hashlib,json,os,fcntl,math,re,time,statistics,tempfile
ROOT=Path(__file__).resolve().parent
ARMS=('baseline','latent','short','bounded')
ORDER=(*ARMS,'repeat')
DECISION='preflight/execution-choice.json'
VERSION='activation-v1'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_bytes())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def headroom():
    import torch
    free,total=torch.cuda.mem_get_info()
    # Free + the worker's allocator reservation excludes other GPU users.
    return min(total,free+torch.cuda.memory_reserved())/2**30-6.5
class Activation:
    def __init__(self,m,arm,budget):
        require(arm in ARMS,'unknown arm')
        self.m=m;self.arm=arm;self.budget=budget;self.original=m.safe_call
        self.clear()
        if arm!='baseline':m.safe_call=self.route
    def clear(self):
        self.calls=dict(latent=0,tail=0,prefix=0)
    def route(self,fn,*args):
        import torch
        if not self.m.training or not torch.is_grad_enabled():return self.original(fn,*args)
        is_body=fn==self.m.body
        n=args[0].size(1) if is_body else args[-1].size(1)
        kind='latent' if is_body and n==1 else 'prefix' if is_body else 'tail'
        take=kind=='latent' or (self.arm in ('short','bounded') and kind=='tail' and n<=32)
        if self.arm=='bounded' and kind=='prefix' and n<=448:take=True
        if take and self.m.device.type=='cuda':
            extra=(5.0 if kind=='prefix' else 1.0 if kind=='tail' else .5)
            take=torch.cuda.memory_allocated()<(self.budget-extra)*2**30
        if take:
            self.calls[kind]+=1
            return fn(*args)
        return self.original(fn,*args)
def attach(m,meta,budget):
    spec=meta['execution']
    require(spec['version']==VERSION and re.fullmatch('[a-f0-9]{64}',spec['decision_sha256']),'bad execution identity')
    m.execution=Activation(m,spec['arm'],budget)
    m.execution_id=spec
