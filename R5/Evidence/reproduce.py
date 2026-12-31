"""CPU-only verification of the exported ScienceQA tables with Python and NumPy."""
import csv, json, math, statistics
from pathlib import Path
import numpy as np

def need(ok,key):
    if not ok: raise ValueError(key)

def equal(a,b,key):
    need(np.allclose(a,b,atol=1e-8,rtol=0),key)

def readcsv(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))

def compare(a,b,groups,seed):
    delta=a-b
    _,g=np.unique(groups,return_inverse=True)
    counts=np.bincount(g)
    sums=np.bincount(g,weights=delta.mean(0))
    r=np.random.default_rng(seed)
    boot=[]
    for k in range(100):
        ids=r.integers(len(counts),size=(100,len(counts)))
        boot.extend(100*sums[ids].sum(1)/counts[ids].sum(1))
    return [100*delta.mean(),*np.percentile(boot,[2.5,97.5]),*(100*delta.mean(1))]

def main(root):
    info=json.loads((root/'results.json').read_text())
    allrows=readcsv(root/'answers.csv')
    need(info['verified_runs'] in [6,9] and info['seeds']==[13,21,42],'scope')
    need(len(allrows)==info['verified_runs']*2017,'rows')
    need([r for r in allrows if r['correct']=='0']==readcsv(root/'errors.csv'),'wrong answers')
    label={};samples={}
    for x in allrows:
        m=x['method'];s=int(x['seed']);i=x['question_id']
        expected=(x['answer'],x['image_group'])
        need(label.setdefault(i,expected)==expected,'label or group')
        v=int(x['correct'])
        need(v==int(int(x['prediction'])==int(x['answer'])),'incorrect score')
        sample=samples.setdefault((m,s),{})
        need(i not in sample,'duplicated prediction')
        sample[i]=v
    keys=sorted(label);groups=[label[i][1] for i in keys]
    need(len(keys)==2017 and len(set(groups))==1799 and len(samples)==info['verified_runs'],'test scope')
    mats={}
    for m,v in info['formal_test'].items():
        mat=np.array([[samples[m,s][i] for i in keys] for s in info['seeds']],dtype=float)
        mats[m]=mat
        scores=100*mat.mean(1)
        equal(scores,v['per_seed_pct'],m)
        equal([scores.mean(),scores.std(ddof=1)],[v['mean_pct'],v['sample_sd_pp']],m)
    for k,c in info['contrasts'].items():
        left,right=k.split(' - ')
        seed=728 if right=='discrete' else 20261222
        calc=compare(mats[left],mats[right],groups,seed)
        equal(calc,[c['delta_pp'],*c['ci95_fixed_seeds_pp'],*c['by_seed_pp']],k)
        d=mats[left]-mats[right]
        equal((d==1).sum(1),c['left_only'],k)
        equal((d==-1).sum(1),c['right_only'],k)
        print(k,'pp and 95% interval',calc[:3])
    counts=readcsv(root/'paired-counts.csv')
    need(len(counts)==3 and [int(x['seed']) for x in counts]==info['seeds'],'pair coverage')
    for i,r in enumerate(counts):
        left,right=mats['rk4'][i],mats['discrete'][i]
        for name,l,v in [('both_correct',1,1),('rk4_only',1,0),('discrete_only',0,1),('both_wrong',0,0)]:
            need(int(r[name])==int(((left==l)&(right==v)).sum()),name)
        equal(int(r['net_correct']),(left-right).sum(),'net')
        equal(float(r['difference_pp']),100*(left-right).mean(),'paired difference')
    err=[r for r in readcsv(root/'errors.csv') if r['method'] in ('rk4','discrete')]
    need(len(err)==1330 and len({r['question_id'] for r in err})==426,'repeated errors')
    validation=readcsv(root/'validation.csv')
    need(len(validation)==4*len(info['details']),'validation panel')
    for d in info['details']:
        panel=[r for r in validation if int(r['seed'])==d['seed'] and r['method']==d['method']]
        need([int(r['step']) for r in panel]==[2250,2500,2750,3000],'grid')
        for r in panel:
            need(int(r['questions'])==1719,'validation n')
            equal(int(r['correct'])*100/1719,float(r['accuracy_pct']),'dev accuracy')
        chosen=max(panel,key=lambda r:int(r['correct']))
        need(int(chosen['step'])==d['selected_step'] and [r for r in panel if r['selected']=='1']==[chosen],'selection')
        equal(float(chosen['accuracy_pct']),d['dev_pct'],'best dev')
    work=readcsv(root/'training-work.csv')
    log=readcsv(root/'committed-updates.csv')
    need(len(work)==6 and len(log)==18000,'training records')
    for r in work:
        u=[x for x in log if x['method']==r['method'] and x['seed']==r['seed']]
        need([int(x['step']) for x in u]==list(range(1,3001)),'sequence')
        need(all(int(x['active_parameters'])==(28159504 if int(x['step'])<=2000 else 29732368) for x in u),'active parameters')
        need(sum(int(x['forward_calls']) for x in u)==int(r['forward_calls'])==9216000,'forward')
        need(sum(int(x['backward_reentries']) for x in u)==int(r['backward_reentries']),'backward')
        need(sum(x['host']=='B' for x in u)==int(r['second_host_updates']),'host')
        equal(sum(float(x['seconds']) for x in u)/3600,float(r['summed_update_h']),'hours')
        equal(statistics.median(float(x['seconds']) for x in u),float(r['median_update_s']),'median')
        equal(max(int(x['allocated_bytes']) for x in u)/2**30,float(r['peak_allocated_GiB']),'memory')
    gs=readcsv(root.parent/'data/analysis/query_results/items.csv')
    need(readcsv(root/'ridge-examples.csv')==[next(r for r in gs if r['seed']=='13' and set(r[a].split())-set(r[b].split())) for a,b in [('gold','predicted'),('predicted','gold')]],'example selection')
    print('Verified predictions, errors, all seed accuracies and paired intervals.')
    print('Verified',len(validation),'validation summaries, 18000 committed updates, 1330 wrong answers on 426 questions in the six primary runs, paired counts and ridge examples.')
    print('NumPy',np.__version__,'/ resampling via default_rng and percentile')
if __name__=='__main__':
    import subprocess,sys
    root=Path(__file__).resolve().parent
    main(root)
    sys.stdout.flush()
    subprocess.run([sys.executable,'-I','-B',str(root/'Training/verify.py')],check=True)

    subprocess.run([sys.executable,'-I','-B',str(root/'Subgroups/analyze.py')],check=True)

    subprocess.run([sys.executable,'-I','-B',str(root/'Efficiency/verify.py')],check=True)

    subprocess.run([sys.executable,'-I','-B',str(root/'RepeatGrid/verify.py')],check=True)

    subprocess.run([sys.executable,'-I','-B',str(root/'CrossSolver/verify.py')],check=True)

    subprocess.run([sys.executable,'-I','-B',str(root/'CrossSolver/changes.py')],check=True)
    subprocess.run([sys.executable,'-I','-B',str(root/'AnswerVariation/audit.py')],check=True)
    subprocess.run([sys.executable,'-I','-B',str(root/'SeedSensitivity/audit.py')],check=True)
    subprocess.run([sys.executable,'-I','-B',str(root/'Seed42/audit.py')],check=True)
    subprocess.run([sys.executable,'-I','-B',str(root/'Visual/audit.py')],check=True)
    need(json.loads((root/'Visual/summary.json').read_bytes())==json.loads((root/'results.json').read_bytes())['visual'],'diagnostic summary')
    subprocess.run([sys.executable,'-I','-B',str(root/'Retention/audit.py')],check=True)
    need(json.loads((root/'Retention/summary.json').read_bytes())==json.loads((root/'results.json').read_bytes())['retention'],'retention summary')
    subprocess.run([sys.executable,'-I','-B',str(root/'Retention/omissions.py')],check=True)
    need(json.loads((root/'Retention/sensitivity.json').read_bytes())==json.loads((root/'results.json').read_bytes())['retention_sensitivity'],'retention sensitivity')
    has_instant='instant' in json.loads((root/'results.json').read_text())
    need((root/'Instant').is_dir()==has_instant,'instant evidence coverage')
    if has_instant:subprocess.run([sys.executable,'-I','-B',str(root/'Instant/verify.py')],check=True)
    info=json.loads((root/'results.json').read_bytes())
    need((root/'Comparison').is_dir()==('comparison' in info)==has_instant,'comparison evidence coverage')
    if has_instant:subprocess.run([sys.executable,'-I','-B',str(root/'Comparison/verify.py')],check=True)
    need((root/'Language').is_dir()==('language' in info),'text evidence coverage')
    if 'language' in info:
        subprocess.run([sys.executable,'-I','-B',str(root/'Language/analyze.py')],check=True)
        need(json.loads((root/'Language/summary.json').read_bytes())==info['language'],'paired text summary')
