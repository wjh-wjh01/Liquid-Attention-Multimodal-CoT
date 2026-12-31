"""Three-seed, paired, group-resampled ScienceQA comparisons. No model execution."""
import argparse
import json
from pathlib import Path
import numpy as np
from protocol import SEEDS, read, dump, digest, hash_data, N_TEST


def require(test, msg):
    if not test:
        raise ValueError(msg)


def records(path):
    return [json.loads(s) for s in read(path).splitlines() if s.strip()]


def vector(path, expected, seed, method, *, run_id=None, step=None, cfg=None):
    rows = records(path)
    seen = {}
    for row in rows:
        key = row['id']
        require(key in expected and key not in seen, f'{path} duplicate or extra ID {key}')
        ref = expected[key]
        require(row['seed']==seed and row['method']==method and row['dataset']=='ScienceQA'
                and row['group']==ref['group'] and row.get('split','test')=='test'
                and row['answer']==ref['answer'] and type(row['answer']) is int,
                f'{path} seed, label, method, split, group or dataset mismatch {key}')
        y = row['prediction']
        require(type(y) is int and 0<=y<len(ref['choices'])
                and row['correct'] is (y==ref['answer']), f'{path} invalid answer {key}')
        if method=='mcout_multi':
            require(row['run_id']==run_id and row['checkpoint']==step and
                    row['attention_calls']==cfg['thoughts'] and row['profile']==cfg['profile']
                    and row['implementation']==cfg['attention'], f'{path} bad Multi trace {key}')
        else:
            require(row['steps']=={'rk4':12,'discrete':48}[method] and row['nfe']==48
                    and row.get('checkpoint') is not None, f'{path} check CT solver budget {key}')
        seen[key]=int(row['correct'])
    require(set(seen)==set(expected), f'Incomplete {path}')
    require(len({str(x['checkpoint']) for x in rows})==1, f'{path} mixed checkpoints')
    return np.asarray([seen[k] for k in sorted(expected)],dtype=float)


def paired(delta, groups, repeats=10000, seed=20261222):
    # Sample groups with replacement. Keep all questions and all matched seeds together.
    _,g=np.unique(np.asarray(groups), return_inverse=True)
    n=np.bincount(g)
    totals=np.bincount(g, weights=delta.mean(axis=0))
    rng=np.random.default_rng(seed)
    draws=[]
    for i in range(0,repeats,128):
        choice=rng.integers(0,len(n),size=(min(128,repeats-i),len(n)))
        draws.extend(100*totals[choice].sum(1)/n[choice].sum(1))
    return dict(difference_pp=100*float(delta.mean()), per_seed_pp=(100*delta.mean(1)).tolist(),
                conditional_ci95_pp=np.percentile(draws,[2.5,97.5]).tolist(),
                groups=len(n),replicates=repeats,bootstrap_seed=seed,
                unit='manifest group, paired across methods and fixed seeds, weighted by item')


def read_seed(folder,cfg,info,seed,expected):
    obj=lambda name:json.loads(read(folder/name))
    a=obj('manifest.json')
    d=obj('complete.json')
    t=obj('test/metrics.json')
    run=hash_data(dict(seed=seed,metadata=a['metadata'],config=cfg,smoke=False,tiny=False))
    require(a['smoke'] is False and a['test_only_fixture'] is False and a['config']==cfg and
            a['seed']==seed==t['seed'] and a['metadata']['data']==info and a['metadata']['cuda']
            and a['use_coconut'] and a['use_multimodal_coconut'] and len(a['attention_shapes'])==12
            and a['num_latent_thoughts']==cfg['thoughts'], 'Not a real matching Multi run')
    require(run==a['run_id']==t['run_id']==d['run_id'] and d['step']==sum(cfg['stages']) and
            t['split']=='test' and t['n']==len(expected) and t['step']==d['selected']
            and t['attention_calls']==cfg['thoughts']*t['n'], 'Run or test protocol mismatch')
    require(d['checkpoint']==f"best-{d['selected']}.pt" and
            digest(folder/d['checkpoint'])==d['model_sha256'], 'Checkpoint mismatch')
    dev=[]
    for step in cfg['selection']:
        v=obj(f'dev-{step}/metrics.json')
        require(v['run_id']==run and v['split']=='dev' and v['n']==info['dev']['n']
                and v['step']==step and v['seed']==seed and v['accuracy']==v['correct']/v['n']
                and v['predictions_sha256']==digest(folder/f'dev-{step}/predictions.jsonl'),
                'Missing or inconsistent dev evidence')
        dev.append((v['accuracy'],step))
    winner=max(dev,key=lambda x:x[0])
    require(winner==(d['best_dev'],d['selected']), 'Wrong dev-selected checkpoint')
    path=folder/'test/predictions.jsonl'
    require(t['predictions_sha256']==digest(path),'Test file changed')
    values=vector(path,expected,seed,'mcout_multi',run_id=run,step=t['step'],cfg=cfg)
    require(t['correct']==int(values.sum()) and t['accuracy']==float(values.mean()),'Metric mismatch')
    return values,t,hash_data(a['metadata'])


def summary(arr):
    means=100*arr.mean(1)
    return dict(per_seed_pct=means.tolist(),mean_pct=float(means.mean()),
                sample_sd_pp=float(means.std(ddof=1)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('plan.json'))
    p.add_argument('--rk4',nargs=3,type=Path,metavar=('R13','R21','R42'))
    p.add_argument('--discrete',nargs=3,type=Path,metavar=('D13','D21','D42'))
    p.add_argument('--save',type=Path)
    args=p.parse_args()
    plan=json.loads(read(args.plan))
    out=Path(plan['out'])
    cfg=plan['cfg']
    ref=Path(plan['manifests']['test'])
    require(digest(ref)==plan['info']['test']['manifest_sha256'],'Test manifest changed')
    original=records(ref)
    gold={x['id']:x for x in original}
    require(len(original)==len(gold)==N_TEST==plan['info']['test']['n'],'Test set size mismatch')
    groups=[gold[k]['group'] for k in sorted(gold)]
    seeds=[read_seed(out/f'seed-{s}',cfg,plan['info'],s,gold) for s in SEEDS]
    require(len({x[2] for x in seeds})==1,'Provenance differs between seeds')
    multi=np.stack([x[0] for x in seeds])
    report=dict(seeds=SEEDS,n_per_seed=len(gold),config=cfg,plan_sha256=digest(args.plan),
                mcout_multi=summary(multi),metrics=[x[1] for x in seeds],
                scope='ScienceQA. CT minus Multi in percentage points. Conditional on these fixed seeds.',
                check='CT backbone, schedule, test provenance and history retention need independent run logs.')
    for name in ('rk4','discrete'):
        paths=getattr(args,name)
        if paths:
            base=np.stack([vector(f,gold,s,name) for f,s in zip(paths,SEEDS)])
            report[name]=dict(**summary(base),vs_multi=paired(base-multi,groups),
                              prediction_sha256=[digest(f) for f in paths])
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    if args.save:
        if args.save.exists():
            raise FileExistsError('Choose a new report name.')
        dump(args.save,report)


if __name__=='__main__':
    main()
