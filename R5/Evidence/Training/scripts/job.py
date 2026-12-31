import sys,os,hashlib,json,time,csv,statistics,math,datetime
from pathlib import Path
from ctmcot.config import Config
from ctmcot.records import read,write
from ctmcot.data import digest,load,draw
from ctmcot.longrun import test_model
from ctmcot.compare import compare
from matched_pair import verify_seed
import torch
def finish():
    queue=read('plan.json')['queue']; audit=[]
    for seed in (13,21,42):
        audit.extend(verify_seed(Path('runs'),seed,Config.read('config.toml')))
    assert len(audit)==6 and all(row['items']==2017 and row['update_count']==3000 for row in audit)
    panels=load('data/panel-01/test.jsonl')
    left=[];right=[];all_errors=[];by={'rk4':[],'discrete':[]};hashes={}
    for item in queue:
        name=item['name'];d=Path('runs')/name;r=Path('runs')/('report-'+name)
        seed=item['seed'];method=item['method']
        train_manifest=read(d/'manifest.json');metrics=read(r/'metrics.json')
        assert train_manifest['config']['seed']==seed
        assert read(d/'trained.json')['last_step']==3000
        assert train_manifest['initial_sha256']==read(Path('runs')/('rk4-'+str(seed))/'manifest.json')['initial_sha256']
        bst=read(d/'best.json')['step'];ck=d/f'step-{bst:06d}'
        assert digest(ck/'model.safetensors')==read(ck/'checkpoint.json')['weights']==read(r/'manifest.json')['checkpoint']
        obs=[json.loads(x) for x in (r/'predictions.jsonl').read_text().splitlines()]
        assert len(obs)==len(panels)
        assert all((p['id'],p['answer'],p['group'])==(q['id'],q['answer'],q['group']) and p['correct']==(p['prediction']==q['answer']) and p['seed']==seed and p['method']==method for p,q in zip(obs,panels))
        assert sum(o['correct'] for o in obs)/len(obs)==metrics['macro_accuracy']
        by[method].append(metrics['macro_accuracy'])
        (left if method=='rk4' else right).append(r)
        all_errors.extend(x for x in obs if not x['correct'])
        for p in [d/'manifest.json',d/'updates.jsonl',d/'best.json',ck/'checkpoint.json',r/'manifest.json',r/'predictions.jsonl',r/'metrics.json',r/'errors.jsonl']:hashes[str(p)]=digest(p)
    results=compare(left,right,10000,728)
    assert results['items']==2017 and results['groups']==1799
    results.update(scope='ScienceQA image multiple-choice subset. Fixed fitted seeds, grouped bootstrap over image stimuli. No FLOP equivalence.',per_method={k:dict(by_seed=dict(zip(('13','21','42'),v)),mean_accuracy=statistics.mean(v),sample_stddev=statistics.stdev(v)) for k,v in by.items()},differences_pp=[100*(x-y) for x,y in zip(by['rk4'],by['discrete'])],flops=None,historical_error_linkage=None)
    with open('reports/paired_audit.csv.tmp','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
    os.replace('reports/paired_audit.csv.tmp','reports/paired_audit.csv')
    write('reports/paired_audit.json',audit);write('reports/paired_accuracy.json',results)
    with open('reports/errors.jsonl.tmp','w') as f:
        for row in all_errors:f.write(json.dumps(row,allow_nan=False)+'\n')
    os.replace('reports/errors.jsonl.tmp','reports/errors.jsonl')
    for p in Path('reports').glob('*'):
        if p.name in ('paired_audit.csv','paired_audit.json','paired_accuracy.json','errors.jsonl'):hashes[str(p)]=digest(p)
    Path('reports/analysis.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
    write('reports/complete.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed=6,paired_seeds=[13,21,42],test_items=2017,errors=len(all_errors),sha256=digest(Path('reports/analysis.sha256'))))
    return results
if __name__=='__main__':
    phase,name=sys.argv[1:3]
    if phase=='analysis':
        print(json.dumps(finish()));sys.exit(0)
    job=next(j for j in read('plan.json')['queue'] if j['name']==name)
    c=Config.read('config.toml');c.method=job['method'];c.steps=job['steps'];c.seed=job['seed'];c.__post_init__()
    path=Path('runs')/name;panel=Path('data/panel-01')
    if phase=='train':
        from checkpoint_policy import train
        result=train(c,panel/'train.jsonl',panel/'dev.jsonl',path,torch.device('cuda'))
    elif phase=='test':
        assert read(path/'trained.json')['last_step']==3000
        result=test_model(path,panel/'test.jsonl',Path('runs')/('report-'+name),torch.device('cuda'))
    else:raise ValueError(phase)
    print(json.dumps(result,allow_nan=False))
