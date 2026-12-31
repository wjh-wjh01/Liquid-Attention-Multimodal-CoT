"""Local runtime guards, checkpoint digests, and read-only CT completion checks."""
import datetime,json,os,time,math,sys,shutil,subprocess,fcntl
from pathlib import Path
from protocol import ROOT,SEEDS,digest,read,dump
from publish import notify
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def get(p):return json.loads(read(p))
def need(ok,reason):
    if not ok:raise ValueError(reason)
def model_check(m):
    need(m.use_coconut and m.use_multimodal_coconut and m.num_latent_thoughts==10,'Multi is disabled')
    a=m.multimodal_latent_attn
    need(type(a).__module__=='pinned_mcout' and a.attn.embed_dim==3584 and a.attn.num_heads==8 and len(a.state_dict())==12,'wrong attention')
    need(m.bridge.in_features==1024 and m.bridge.out_features==3584,'bridge mismatch')

def checkpoint_note(path,step,run_id):
    rec=dict(step=step,run_id=run_id,sha256=digest(path),bytes=path.stat().st_size,utc=now())
    dump(path.with_suffix('.json'),rec)
    if path.name=='last.pt':
        with (path.parent/'checkpoint-history.jsonl').open('a') as f:
            f.write(json.dumps(rec)+'\n');f.flush();os.fsync(f.fileno())
def checked(path,run_id):
    rec=get(path.with_suffix('.json'))
    need(rec['run_id']==run_id and rec['bytes']==path.stat().st_size and rec['sha256']==digest(path),'checkpoint hash mismatch')
    return rec

def readback(m,opt,path,run_id):
    import torch
    from engine import modules
    ck=checked(path,run_id)
    obj=torch.load(path,map_location='cpu',weights_only=True)
    need(obj['run_id']==run_id and obj['step']==ck['step']==1,'smoke checkpoint id mismatch')
    params=modules(m)
    need(set(params)==set(obj['state']),'readback parameter keys')
    for k,v in params.items():
        need(torch.equal(v.detach().cpu(),obj['state'][k]),'model readback '+k)
    state=opt.state_dict()
    need(state['param_groups']==obj['optimizer']['param_groups'],'AdamW parameter groups')
    actual=state['state'];saved=obj['optimizer']['state']
    need(set(actual)==set(saved) and actual,'AdamW parameter state')
    tensors=0
    for idx,slots in actual.items():
        need(set(slots)==set(saved[idx]) and int(slots['step'])==1,'AdamW step or slots')
        for key,x in slots.items():
            need(torch.equal(x.detach().cpu(),saved[idx][key]),'AdamW readback '+key)
            tensors+=1
    return dict(step=1,parameter_tensors=len(params),optimizer_tensors=tensors,all_equal=True,sha256=ck['sha256'])


def events(kind,**fields):notify(kind,**fields)
def guard(m,forced=False):
    if m.device.type!='cuda':return
    if (Path(os.environ['REPLAY_OUTPUT'])/'PAUSE').is_file():raise SystemExit(75)
