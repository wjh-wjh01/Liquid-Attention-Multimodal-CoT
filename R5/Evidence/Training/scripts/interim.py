"""Fixed warm-up endpoint, secondary development analysis. No selection, no test loading."""
import csv,sys,os,statistics,json,datetime,hashlib,runpy
from pathlib import Path
from ctmcot import longrun as lr
from ctmcot.config import Config
from ctmcot.data import load,digest
from ctmcot.records import read,write,restore,stamp
from ctmcot.evaluate import metrics
from ctmcot.model import CTMCoT
import torch
import numpy as np
from collections import defaultdict
base=Path('reports/interim')
step=100
def fit(name):
    original=lr.event
    def record(kind,**fields):
        original(kind,**fields)
        if kind=='updated' and fields['step']==step:
            assert Path('runs',name,'step-000100','checkpoint.json').is_file()
            lr.paused('locked 100-update development assessment',step=step)
    lr.event=record
    sys.argv=['scripts/job.py','train',name]
    runpy.run_path('scripts/job.py',run_name='__main__')
def score(name):
    if lr.requested():lr.paused('before development scoring')
    directory=Path('runs')/name
    ck=directory/'step-000100'
    s=read(ck/'checkpoint.json')
    cfg=Config(**s['config'])
    assert s['step']==cfg.warmup==step and cfg.stage(step)==0 and s['selected'] is None
    assert name==cfg.method+'-'+str(cfg.seed)
    assert s['sources']==lr.manifest(cfg,torch.device('cpu'),{})['sources']
    dev=Path('data/panel-01/dev.jsonl')
    rows=load(dev);assert len(rows)==1719 and stamp(rows)==s['dev'] and digest(dev)==s['inputs']['dev']
    assert not set(s['train']['identities'])&set(s['dev']['identities'])
    device=torch.device('cuda');lr.check_gpu(device)
    net=CTMCoT(cfg,device,False)
    restore(net,ck);net.stage(0);net.eval()
    path=base/name;path.mkdir(exist_ok=True)
    lr.match(path/'manifest.json',dict(role='interim_dev_only',selection=False,step=step,checkpoint=s['weights'],seed=cfg.seed,method=cfg.method,dev_sha256=digest(dev),sources=s['sources'],initial_sha256=s['initial_sha256'],config=s['config']))
    pred=lr.evaluate_rows(net,rows,s['weights'],path/'predictions.jsonl','interim_dev',step)
    result=metrics(pred)
    assert result['n']==result['labeled']==1719 and result['mean_nfe']==48
    result.update(role='interim_dev_only',used_for_selection=False,step=step,checkpoint=s['weights'],predictions_sha256=digest(path/'predictions.jsonl'),test_accuracy=None,flops=None)
    write(path/'metrics.json',result)
    lr.event('interim_dev_complete',job=name,step=step,items=len(pred),dev_accuracy=result['macro_accuracy'])
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def compare_seed(seed):
    data=[];meta=[];jour=[]
    for method in ('rk4','discrete'):
        name=f'{method}-{seed}';d=base/name;tr=Path('runs')/name
        manifest=read(d/'manifest.json');score=read(d/'metrics.json')
        assert score['predictions_sha256']==digest(d/'predictions.jsonl')
        assert manifest['checkpoint']==score['checkpoint']==read(tr/'step-000100/checkpoint.json')['weights']
        assert manifest['step']==100 and manifest['method']==method and manifest['seed']==seed
        obs=lines(d/'predictions.jsonl');j=lines(tr/'updates.jsonl')[:step]
        assert len(j)==100 and len(obs)==1719 and all(r['nfe']==48 and r['checkpoint']==manifest['checkpoint'] and r['seed']==seed and r['method']==method and r['correct']==(r['prediction']==r['answer']) for r in obs)
        assert all(x['step']==idx and x['forward_calls']==3072 and len(x['items'])==64 for idx,x in enumerate(j,1))
        assert score['macro_accuracy']==sum(x['correct'] for x in obs)/len(obs)
        data.append(obs);meta.append(manifest);jour.append(j)
    for key in ('dev_sha256','initial_sha256','sources'):assert meta[0][key]==meta[1][key]
    assert all(meta[0]['config'][k]==v for k,v in meta[1]['config'].items() if k not in ('method','steps'))
    assert all(all(l[k]==r[k] for k in ('items','lr','step','stage','active_parameters','forward_calls')) for l,r in zip(*jour))
    assert all(all(l[k]==r[k] for k in ('id','group','answer','extra_score_calls')) for l,r in zip(*data))
    assert len({row['id'] for row in data[0]})==1719
    delta=np.array([int(l['correct'])-int(r['correct']) for l,r in zip(*data)])
    values=[sum(r['correct'] for r in arm)/len(arm) for arm in data]
    rec=dict(seed=seed,step=100,role='interim_dev_only',dev_items=1719,rk4_accuracy=values[0],discrete_accuracy=values[1],rk4_minus_discrete_pp=float(100*delta.mean()),rk4_only_correct=int((delta==1).sum()),discrete_only_correct=int((delta==-1).sum()),same_correctness=int((delta==0).sum()),paired_draws_verified=True,rk4_seconds=sum(j['seconds'] for j in jour[0]),discrete_seconds=sum(j['seconds'] for j in jour[1]),test_accuracy=None,flops=None)
    return rec,delta,[(x['id'],x['group']) for x in data[0]]
def summarize(seed):
    seeds=[13,21,42];assert seed in seeds
    rows=[];deltas=[];panel=None
    for k in seeds[:seeds.index(seed)+1]:
        rec,delta,index=compare_seed(k)
        if panel is not None:assert panel==index
        panel=index;rows.append(rec);deltas.append(delta)
    summary=dict(utc=lr.utc(),split='dev',role='fixed warmup endpoint only, exploratory, not used for selection',seeds=[r['seed'] for r in rows],paired=rows,three_seed_means=None,sample_sd=None,paired_difference_pp=None,paired_fixed_seed_95pct_interval_pp=None,final_test_accuracy=None,flops=None)
    if len(rows)==3:
        summary['three_seed_means']={m:statistics.mean(r[m+'_accuracy'] for r in rows) for m in ['rk4','discrete']}
        summary['sample_sd']={m:statistics.stdev(r[m+'_accuracy'] for r in rows) for m in ['rk4','discrete']}
        diff=np.mean(deltas,axis=0)*100
        group=defaultdict(lambda:[0.,0])
        for (_,g),v in zip(panel,diff):group[g][0]+=v;group[g][1]+=1
        assert len(group)==1652
        m=np.asarray([group[g] for g in sorted(group)]);rng=np.random.default_rng(728);boot=[]
        for i in range(100):
            idx=rng.integers(len(m),size=(100,len(m)))
            z=m[idx].sum(axis=1);boot.extend((z[:,0]/z[:,1]).tolist())
        summary.update(paired_difference_pp=float(diff.mean()),paired_fixed_seed_95pct_interval_pp=np.percentile(boot,[2.5,97.5]).tolist(),draws=10000,resampling_seed=728,groups=len(m))
    target=base/'paired_dev.csv'
    with target.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(target.with_suffix('.tmp'),target)
    write(base/'paired_dev.json',summary)
    write(base/f'paired-through-{seed}.json',summary)
    print(json.dumps(summary,allow_nan=False))
if __name__=='__main__':
    phase,name=sys.argv[1:3]
    if phase=='warmup':fit(name)
    elif phase=='interim':score(name)
    elif phase=='pair_dev':summarize(int(name.split('-')[-1]))
    else:raise ValueError(phase)
