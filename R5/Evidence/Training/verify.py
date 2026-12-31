"""CPU-only audit. Run from any location with Python and NumPy. No model imports."""
from pathlib import Path
import csv, hashlib, json, random, sys, collections, itertools, math
import numpy as np
HERE=Path(__file__).resolve().parent
E=HERE.parent
def data(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as src:return list(csv.DictReader(src))
def check(ok,k):
    if not ok:raise ValueError(k)
def audit():
    src=data(HERE/'source-map.json')
    for k,v in src.items():
        check(sha(HERE/k)==v['distributed_sha256'],k)
        if k.endswith('.py'):compile((HERE/k).read_bytes(),k,'exec')
    policy=data(HERE/'activation-policy.json')
    check(policy['source_sha256']==sha(HERE/'scripts/ct_activation.py') and policy['base_plan_sha256']==sha(HERE/'plan.json'),'activation source')
    panel=read(HERE/'splits.csv');seeds=[13,21,42]
    inputs={n:{x['question_id']:x for x in panel if x['split']==n}for n in ['train','dev','test']}
    check(len(panel)==8462 and [len(v)for v in inputs.values()]==[4726,1719,2017],'split sizes')
    ig=[{x['image_group']for x in v.values()}for v in inputs.values()]
    check([len(v)for v in ig]==[4352,1652,1799] and len(set.union(*ig))==sum(map(len,ig)) and len({r['question_id']for r in panel})==8462,'cross-split overlap')
    hist=HERE/'receipts';runs=data(hist/'runs.json')
    steps=read(hist/'steps.csv');log=read(E/'committed-updates.csv')
    actual={(r['method']+'-'+r['seed'],int(r['step'])):r for r in log}
    raw={(r['run'],int(r['step'])):r for r in steps}
    check(len(actual)==len(raw)==len(steps)==len(log)==18000,'journal')
    table=read(E/'training-work.csv');segments=read(hist/'segments.csv')
    b=data(hist/'host_B.json');env=data(HERE/'environment.json')
    check(b['pinned']==env['sources'] and b['packages']==env['packages'],'B environment')
    check(all(src['code/ctmcot/'+k]['original_sha256']==v for k,v in env['sources'].items()),'core')
    check(len(segments)==32 and len(b['receipts'])==18,'receipt count')
    bset=set()
    for rec in b['receipts']:
        for k,v in rec['sources'].items():
            check(v==src['history/host_B_adapter.py.txt' if k=='worker48.py' else k]['original_sha256'],'B source')
        if rec['used_for_committed_update']:bset.add((rec['attempt_sha256'],rec['receipt_sha256']))
    check(len(bset)==12 and bset=={(x['attempt_sha256'],x['receipt_sha256']) for x in segments if x['host']=='B'},'B receipt linkage')
    launches=data(hist/'launches.json')
    check(len(launches)==len(segments)==len({x['attempt_sha256'] for x in launches}),'launch count')
    for rec,item in zip(launches,segments):
        check(all(str(rec[k])==item[k] for k in ('first_update','last_update','host','attempt_sha256')) and rec['job']==item['run'] and rec['launch_sha256']==item['receipt_sha256'] and ' '.join(rec['command'])==item['command'],'launch receipt')
        if rec['host']=='A':check(rec['offline'] and rec['omp_threads']==3 and rec['gpu_model']==env['gpu'],'launch environment')
        x=rec['activation']
        if x:check(x['job']==item['run'] and x['original_sha256']==item['activation_receipt_sha256'] and x['runner_sha256']==item['checkpoint_wrapper_sha256'] and x['source_sha256']==policy['source_sha256'] and x['activated_from']==policy['first_update'][rec['job'].split('-')[1]] and not x['solver_recompute'] and x['max_lm_tokens_per_item']==480,'activation receipt')
        else:check(not item['activation_receipt_sha256'],'missing activation receipt')
        x=rec['autosave']
        if x:check(x['original_sha256']==item['autosave_receipt_sha256'] and x['script_sha256']==item['checkpoint_wrapper_sha256'] and x['policy_sha256']==sha(HERE/'checkpoint-policy.json') and x['job']==item['run'] and (x['checkpoint_every'],x['permanent_every'])==(10,50),'autosave receipt')
        else:check(not item['autosave_receipt_sha256'],'missing autosave receipt')
    hosts={}
    for x in segments:
        check(x['job_or_adapter_sha256'] in [src[n]['original_sha256']for n in ['history/host_B_adapter.py.txt','scripts/job.py','history/initial_job.py']],'entry')
        if x['checkpoint_wrapper_sha256']:check(x['checkpoint_wrapper_sha256']in [src[n]['original_sha256']for n in ['history/autosave_checkpoint_policy.py','scripts/checkpoint_policy.py']],'wrapper')
        for j in range(int(x['first_update']),int(x['last_update'])+1):
            key=(x['run'],j)
            check(key not in hosts and actual[key]['host']==x['host'],'segment link')
            hosts[key]=x['host']
            if j>=policy['first_update'][x['run'].split('-')[1]]:check(x['activation_source_sha256']==policy['source_sha256'] and len(x['activation_receipt_sha256'])==64,'unlinked activation')
    check(len(hosts)==18000,'incomplete host map')
    train=sorted(inputs['train']);hashes=[]
    for seed,cut in zip(seeds,[101,101,42]):
        methods=[f'{m}-{seed}'for m in ['rk4','discrete']]
        a,b=[runs[m]for m in methods]
        check(a['initial_sha256']==b['initial_sha256'] and len(a['initial_sha256'])==64,'initial state')
        check({k for k in a['config']if a['config'][k]!=b['config'][k]}=={'method','steps'},'training settings')
        check(policy['first_update'][str(seed)]==cut,'cut')
        agg=hashlib.sha256();used=set()
        for step in range(1,3001):
            rng=random.Random(f'ctmcot:{seed}:{step}')
            ids=[rng.choice(train)for _ in range(64)];used.update(ids)
            line=(json.dumps([['ScienceQA',i]for i in ids],separators=(',',':'))+'\n').encode()
            agg.update(line);dig=hashlib.sha256(line).hexdigest()
            l,r=[raw[m,step]for m in methods]
            check(all(l[k]==r[k]for k in ('lr_language','lr_new','lr_vision','draw_sha256','stage')) and l['draw_sha256']==dig and int(l['stage'])==(step-1)//1000,'ordered draw or training mismatch')
            for name,peak,start in [('lr_language',2e-5,0),('lr_new',1e-4,0),('lr_vision',1e-5,2000)]:
                age=step-start
                factor=max(age,0)/100 if age<=100 else .55+.45*math.cos(math.pi*(age-100)/(2900-start))
                check(math.isclose(float(l[name]),peak*factor,rel_tol=1e-12),name)
            for method,item in zip(methods,[l,r]):
                row=actual[method,step]
                check(int(row['forward_calls'])==3072 and int(row['backward_reentries'])==(3072 if step<cut else 0),'call count')
                check(int(row['active_parameters'])==(28159504 if step<=2000 else 29732368),'parameter count')
                mx=item['max_retained_tokens']
                check((step<cut and mx=='')or(step>=cut and mx!=''and 0<=int(mx)<=480),'activation')
        check(len(used)==4726,'training coverage')
        hashes.append(agg.hexdigest())
        for m in methods:
            v=runs[m];check(v['restored_after_update_1']['all_equal'] and v['restored_after_update_1']['step']==1,'reload receipt')
            row=next(x for x in table if x['method']+'-'+x['seed']==m)
            check(row['updates_sha256']==v['updates_sha256'],'update digest')
    print('Verified six runs, 32 segments, 18,000 commits, 576,000 paired ordered draws and 6 first-step reload receipts.')
    print('Draw hashes by seed (13,21,42)',hashes)
    dev=inputs['dev'];gold={};sets=collections.defaultdict(dict)
    for row in read(E/'validation-answers.csv'):
        k=row['question_id'];tag=(row['method'],row['seed'],row['step'])
        check(k in dev and k not in sets[tag] and row['image_group']==dev[k]['image_group'] and gold.setdefault(k,row['answer'])==row['answer'],'validation ID or label')
        check(int(row['correct'])==int(row['answer']==row['prediction']),'validation flag')
        sets[tag][k]=int(row['correct'])
    expected=len(read(E/'by-seed.csv'))*4
    check(expected in (24,36) and len(sets)==expected,'validation panels')
    for r in read(E/'validation.csv'):
        u=sets[r['method'],r['seed'],r['step']]
        check(set(u)==set(dev) and sum(u.values())==int(r['correct']),'validation totals')
    print(f'Verified {expected*1719:,} individual predictions across {expected} validation panels.')
    templates(inputs)
def templates(inputs):
    obs=read(E/'answers.csv');rows={(x['question_id'],int(x['seed']),x['method']):x for x in obs}
    check(len(rows)==len(obs),'repeated predictions')
    seen={x['template_id']for x in inputs['train'].values()};t=inputs['test'];keys=sorted(t)
    def tpl(k):return t[k]['template_id']
    pairs=read(HERE/'switch-design.csv');matched=[p for p in pairs if tpl(p['a'])in seen]
    check([len(pairs),len({tpl(p['a'])for p in pairs}),len(matched),len({tpl(p['a'])for p in matched})]==[93,57,86,50],'switch coverage')
    check(all(tpl(p['a'])==tpl(p['b'])and t[p['a']]['image_group']!=t[p['b']]['image_group']and rows[p['a'],13,'rk4']['answer']!=rows[p['b'],13,'rk4']['answer']for p in pairs),'switch identity')
    check(len({p[k]for p in pairs for k in ('a','b')})==186,'switch reuse')
    parent={};img={};text={}
    def root(i):
        while i in parent:i=parent[i]
        return i
    def join(i,j):
        u,v=sorted((root(i),root(j)))
        if u!=v:parent[v]=u
    for i in keys:
        join(i,img.setdefault(t[i]['image_group'],i));join(i,text.setdefault(tpl(i),i))
    groups,idx=np.unique([root(i)for i in keys],return_inverse=True)
    check(len(groups)==1587 and len(text)==1804 and len(set(text)&seen)==150,'template components')
    m=np.zeros((len(groups),4));nets=np.zeros((2,3),int)
    for i,j in zip(keys,idx):
        k=int(tpl(i)not in seen)
        for s,seed in enumerate([13,21,42]):
            a,b=[rows[i,seed,x] for x in ['rk4','discrete']]
            check(a['image_group']==b['image_group']==t[i]['image_group'] and a['answer']==b['answer'],'item linkage')
            d=int(a['correct'])-int(b['correct']);nets[k,s]+=d;m[j,k*2]+=d;m[j,k*2+1]+=1
    check(m.sum(0).tolist()==[22,1023,-2,5028]and nets.tolist()==[[2,7,13],[-3,-5,6]],'post hoc rows')
    def effect(d):
        a=d[...,0]/d[...,1];b=d[...,2]/d[...,3]
        return 100*np.stack((a,b,a-b,(d[...,0]+d[...,2])/(d[...,1]+d[...,3])),axis=-1)
    rng=np.random.default_rng(728);z=[]
    for i in range(100):
        v=m[rng.integers(len(m),size=(100,len(m)))].sum(1)
        check((v[:,[1,3]]>0).all(),'zero denominator');z.extend(effect(v))
    result=np.column_stack([effect(m.sum(0)),np.percentile(z,[2.5,97.5],axis=0).T])
    check(np.array_equal(result.round(2),[[2.15,-.81,4.96],[-.04,-.77,.74],[2.19,-.88,5.10],[.33,-.46,1.13]]),'post hoc interval')
    print('Exploratory fixed-seed sensitivity, percentage points. 1,587 components, 10,000 draws, seed 728.')
    for k,v in zip(['Match','No match','Match minus no match','Overall'],result):print(k,*v)
if __name__=='__main__':audit()
