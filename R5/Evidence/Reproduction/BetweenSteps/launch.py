"""Dedicated adapter for one configuration. Reinvoke after exit 76 for a cold process."""
import os,sys,argparse,json,time,fcntl
from pathlib import Path as P
if not __debug__:raise RuntimeError('Assertions required')
D=P(__file__).resolve().parent
is_i=D.name=='Instant'
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('arm',choices=['instant'] if is_i else ['carry','reset'])
ap.add_argument('--panel',type=P,required=True)
ap.add_argument('--seed',type=int,required=True,choices=[13,21,42])
ap.add_argument('--models',type=P,required=True)
ap.add_argument('--output',type=P)
ap.add_argument('--check',action='store_true')
a=ap.parse_args()
sys.path.insert(0,str(D))
def read(p):return json.loads(p.read_bytes())
q=read(D/'identities.json')
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',ROOT=str(D),RUN_ATTEMPT=str(D),EXPECTED_INIT=q['initial'][str(a.seed)],**{k.upper()+'_ASSOC':v for k,v in q['assoc'].items()})
from ctmcot.config import Config
from ctmcot.data import load,digest
from ctmcot.records import stamp
import torch,checkpoint_policy
from ctmcot import longrun as lr
c=Config.read(D/'config.toml');c.seed=a.seed
if not is_i:c.carry_scores=a.arm=='carry'
c.language=str((a.models/'qwen').resolve());c.vision=str((a.models/'clip').resolve());c.__post_init__()
assert c.method==('instant'if is_i else 'rk4') and c.diffusion==(0 if is_i else .1)
for k,v in q['assoc'].items():assert stamp(load(a.panel/(k+'.jsonl')))['association']==v
checkpoint_policy.policy()
for folder in (c.language,c.vision):assert (P(folder)/'config.json').is_file()
print('Verified split associations, configuration and checkpoint policy',flush=True)
if a.check:sys.exit(0)
assert a.output and torch.cuda.device_count()==1
job=a.output/f'{a.arm}-{a.seed}';job.mkdir(exist_ok=True,parents=True)
lock=(job/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
att=job/'attempts'/str(time.time_ns());att.mkdir(parents=True)
os.environ.update(EXPECTED_CARD=str(torch.cuda.get_device_properties(0).uuid),EXPECTED_GPU=torch.cuda.get_device_name(),RUN_ATTEMPT=str(att))
lr.ATT=att;lr.ctl=job
train=job/'train';test=job/'test'
if not (train/'trained.json').exists():
 checkpoint_policy.train(c,a.panel/'train.jsonl',a.panel/'dev.jsonl',train,torch.device('cuda'));sys.exit(76)
assert read(train/'trained.json')['last_step']==3000 and read(train/'resume-check.json')['all_equal']
if not (test/'metrics.json').exists():lr.test_model(train,a.panel/'test.jsonl',test,torch.device('cuda'))
print(read(test/'metrics.json'))
