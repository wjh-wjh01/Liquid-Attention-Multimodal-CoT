"""Offline replay adapter. Run only on a dedicated device."""
from pathlib import Path as P
import argparse,os,json,sys
D=P(__file__).resolve().parent
if not __debug__:raise RuntimeError('Assertions required')
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('action',choices=['check','smoke','train','test'])
ap.add_argument('--seed',type=int,choices=[13,21,42],default=13)
ap.add_argument('--panel',type=P,required=True)
ap.add_argument('--models',type=P,required=True)
ap.add_argument('--source',type=P,required=True)
ap.add_argument('--output',type=P)
a=ap.parse_args()
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
sys.path.insert(0,str(D))
import policy,protocol as p,engine,execution as ex,multi,torch,transformers,peft
v=json.loads((D/'formal.json').read_bytes())[str(a.seed)]
o=v['metadata'];cfg=v['config'];doc=policy.approved()
assert policy.scheme(doc)==o['execution'] and multi.SHA==o['attention_sha256'] and multi.COMMIT==o['upstream_reference']
for n in ['engine.py','multi.py','ctdata.py','protocol.py']:assert p.digest(D/n)==o['code'][n]
multi.official_class(a.source)
paths=(a.models/'qwen',a.models/'clip',a.source)
rows,d=p.dataset({s:a.panel/(s+'.jsonl')for s in ('train','dev','test')})
assert d==o['data'] and p.weights(paths[0])==o['language'] and p.weights(paths[1])==o['vision']
assert str(torch.__version__)==o['torch'] and transformers.__version__==o['transformers'] and peft.__version__==o['peft']
print('PASS: pinned inputs, shared draws, policy and upstream source verified',flush=True)
if a.action=='check':sys.exit()
assert a.output and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(including_emulation=False)
a.output.mkdir(parents=True,exist_ok=True)
os.environ['REPLAY_OUTPUT']=str(a.output.resolve())
import fcntl
lock=(a.output/'.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
meta=dict(o,gpu=torch.cuda.get_device_name(),python=sys.version.split()[0],cuda=torch.version.cuda,code={s.name:p.digest(s)for s in sorted(D.glob('*.py'))},adapter='offline-v1')
if a.action=='smoke':
 assert a.seed==13
 meta['execution']=policy.ORIGIN
 folder=a.output/'smoke-13'
else:
 proof=json.loads((a.output/'smoke-13/smoke.json').read_bytes())
 assert proof['attention_forward_calls']==640 and proof['attention_grad_norm']>0 and proof['attention_max_abs_delta_first8192']>0
 assert proof['model_sha256']==p.digest(a.output/'smoke-13/last.pt')
 assert json.loads((a.output/'smoke-13/manifest.json').read_bytes())['run_id']==p.hash_data(dict(seed=13,metadata=dict(meta,execution=policy.ORIGIN),config=cfg,smoke=True,tiny=False))
 policy.instrument(engine,ex,doc)
 folder=a.output/f'seed-{a.seed}'
engine.experiment(cfg,paths,rows,meta,a.seed,folder,a.action,resume=a.action=='train',save_every=10)
