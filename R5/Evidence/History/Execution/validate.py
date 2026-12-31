"""Isolated replay. No formal journal, dev/test access, or score selection."""
from receipt import *
import random,dataclasses,signal,traceback
def trial(arm,ck,rec,folder):
 os.environ.update(CUDA_VISIBLE_DEVICES=CARD,CUBLAS_WORKSPACE_CONFIG=':4096:8',ROOT=str(D),RUN_ATTEMPT=str(folder))
 import torch,ct_activation
 from frozen_cache import Frozen,dynamics
 from ctmcot import longrun as lr
 from ctmcot.config import Config
 from ctmcot.records import parameters,stamp,restore
 from ctmcot.data import load,draw,prompt,suffix
 from ctmcot.backbones import Transformers
 assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==CARD.removeprefix('GPU-')
 torch.use_deterministic_algorithms(True)
 torch.utils.deterministic.fill_uninitialized_memory=False
 device=torch.device('cuda')
 c=Config.read('config.toml');c.seed=seed;c.carry_scores=arm=='carry';c.__post_init__()
 orig=Transformers.__init__
 def init(self,c,device,allow=False):
  assert not allow
  orig(self,dataclasses.replace(c,language=str(B/'models/qwen'),vision=str(B/'models/clip')),device,False)
 Transformers.__init__=init
 rows=load(B/'data/panel-01/train.jsonl')
 assert len(rows)==4726 and stamp(rows)['association']==cfg['assoc']['train']
 torch.manual_seed(seed);random.seed(seed)
 m=lr.CTMCoT(c,device,False)
 assert lr.init_digest(m)==cfg['initial'][str(seed)]
 meta=read(ck/'checkpoint.json')
 assert meta['config']==dataclasses.asdict(c) and not meta['pending_dev']
 rec.update(step=meta['step'],weights=meta['weights'],adam=meta['optimizer'],checks=[],torch=str(torch.__version__),cuda=torch.version.cuda)
 first=read('activation-policy.json')['first_update'][str(seed)]
 j=max(first,meta['step']+1)
 assert j<=1000
 pars=parameters(m)
 def digest(tensors):
  ch=hashlib.sha256();n=0
  for name,t in tensors:
   ch.update((name+str(t.dtype)+str(tuple(t.shape))).encode()+b'\0')
   ch.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes());n+=1
  return [n,ch.hexdigest()]
 def reset(step,carry):
  m.zero_grad(set_to_none=True)
  m.cfg.carry_scores=carry
  opt=lr.optimizer(m)
  restore(m,ck,opt)
  m.train();m.stage(c.stage(step));lr.schedule(c,opt,step)
  m.dynamics.count_training_field_calls=True;m.dynamics.training_field_calls=0
  return opt
 def prime(cache,items,stage):
  b=m.backbone
  for r in items:
   ids=b.encode(prompt(r))
   for x in [*r['choices'],suffix(r,stage),*r.get('facts',[])]:b.encode(x)
   y,=b.patches(r['_paths']); assert not y.requires_grad and y.shape==(256,1024)
   dynamics.grid_edges([(len(ids),16,16)],y.device)
  assert cache.stats['clip']>=len(items) and cache.size>0
 def play(step,carry,items,cached,strict=True):
  assert not lr.requested()
  stage=c.stage(step)
  opt=reset(step,carry)
  cache=Frozen(m) if cached else None
  if cache:
   m.stage(0)
   prime(cache,items,stage)
   m.stage(stage)
   if stage==2:assert not cache.images and not cache.allowed
  ctrl=ct_activation.attach(m) if step>=first else None
  losses=[];scores=[];fwd=bwd=0
  plain=m.choices
  def grab(row,prefix):
   result=plain(row,prefix)
   scores.append(result.detach())
   return result
  m.choices=grab
  try:
   torch.cuda.synchronize();t=time.perf_counter()
   for i,r in enumerate(items):
    torch.manual_seed(seed+step*64+i)
    before=m.dynamics.training_field_calls
    z,n=m(r,stage)
    mid=m.dynamics.training_field_calls
    assert mid-before==n==m.dynamics.last_scores==m.dynamics.last_temperatures==m.dynamics.last_nfe==48
    (z/64).backward()
    fwd+=n;bwd+=m.dynamics.training_field_calls-mid
    losses.append(float(z.detach()))
   torch.cuda.synchronize();dt=time.perf_counter()-t
   assert len(scores)==len(items) and fwd==len(items)*48
   if ctrl:assert bwd==0 and ctrl.stats()['examples']==len(items)
   stats=cache.snapshot() if cache else None
   if cache:
    if stage<2:assert stats['hit']>=len(items)
    else:assert stats['bypass']==len(items) and not stats['entries']
    assert stats['text']-stats['text_miss']>=len(items) and stats['edge']-stats['edge_miss']>=len(items),stats
   if not strict:return dt
   if stage==2:assert any(p.grad is not None and float(p.grad.norm())>0 for p in m.backbone.vision.parameters())
   g=digest((k,p.grad)for k,p in pars.items()if p.grad is not None)
   grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
   opt.step();torch.cuda.synchronize()
   return dict(seconds=dt,cache=stats,values=dict(loss=losses,choice_scores=[s.tolist()for s in scores],
    predictions=[int(s.argmax())for s in scores],grad_norm=grad,forward=fwd,backward=bwd,
    rng=digest([('cpu',torch.get_rng_state()),('cuda',torch.cuda.get_rng_state())]),grads=g,
    params=digest(pars.items()),adam=digest((k+'/'+s,v)for k,p in pars.items()for s,v in sorted(opt.state.get(p,{}).items()))))
  finally:
   m.choices=plain
   if ctrl:ctrl.remove()
   if cache:cache.remove()
 def record():put(folder/'progress.json',rec)
 for step,carry,count in [(j,arm=='carry',64),(1001,arm!='carry',3),(2001,arm=='carry',3),(2,arm!='carry',2)]:
  items=draw(rows,seed,step,64)[:count]
  a=play(step,carry,items,False);b=play(step,carry,items,True)
  diff=[k for k,v in a['values'].items() if v!=b['values'][k]]
  rec['checks'].append(dict(step=step,carry=carry,n=count,ids=[r['id']for r in items],base=a,cached=b,equal=not diff,different=diff))
  record()
  if diff:raise ValueError('unequal '+str(diff))
 # Alternate order on two independent training draws. Native arithmetic in a
 # diagnostic process still uses its preallocated deterministic BLAS workspace.
 torch.use_deterministic_algorithms(False)
 times=[[],[]]
 for step,order in [(j,(True,False)),(j+1,(False,True))]:
  items=draw(rows,seed,step,64)[:16]
  for use in order:times[int(use)].append(play(step,arm=='carry',items,use,False))
 rec.update(timing_windows=times,native_base=sum(times[0])*2,native_cache=sum(times[1])*2,
            free_MiB=torch.cuda.mem_get_info()[0]//2**20,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
 record()
 assert rec['free_MiB']>6000
 assert rec['native_cache']<rec['native_base'],'no measured speed benefit'
def probe(arm,ck,sig,budget):
 start=time.time()
 folder=D/'runs'/arm/'cache-audit'/str(time.time_ns());folder.mkdir(parents=True)
 x=dict(host=h,seed=seed,arm=arm,card=CARD,protocol=pin,manifest=sig,at=start,pid=os.getpid(),passed=False,limit=budget)
 put(started,x);put(folder/'start.json',x)
 # Independent hard timeout is enforced by the supervisor, even for CUDA hangs.
 try:
  trial(arm,ck,x,folder)
  x.update(passed=True,reason='exact-and-faster')
 except Exception as e:
  x.update(reason=type(e).__name__,detail=str(e)[:280]);traceback.print_exc()
 x.update(elapsed=time.time()-start)
 if x['elapsed']>=budget:x.update(passed=False,reason='timeout')
 put(folder/'decision.json',x);put(data,x)
 print('cache gate',x['passed'],x['reason'],x['elapsed'],flush=True)
