"""Recompute post hoc 7B instantaneous-attention contrasts from paired item records."""
from pathlib import Path as P
import json,gzip,csv,hashlib,math
import numpy as np
A=('rk4','discrete');S=(13,21,42);H=('48','56');N=2017
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def check_summary(x,y):
    if isinstance(x,dict):
        need(x.keys()==y.keys(),'summary keys')
        for k in x:check_summary(x[k],y[k])
    elif isinstance(x,list):
        for a,b in zip(x,y,strict=True):check_summary(a,b)
    elif type(x)==float:need(math.isfinite(x) and abs(x-y)<1e-10,'numeric mismatch')
    else:need(x==y,'summary mismatch')
def intervals(groups,vectors):
    labels,idx=np.unique(groups,return_inverse=True)
    g=len(labels);need(g==1799 and len(groups)==N,'clusters')
    mat=np.zeros((g,1+len(vectors)));np.add.at(mat,idx,np.column_stack([np.ones(N),*vectors]))
    rng=np.random.default_rng(728);out=[]
    for i in range(0,10000,96):
        draw=rng.integers(0,g,size=(min(96,10000-i),g))
        v=mat[draw].sum(1);out.append(v[:,1:]/v[:,:1])
    return np.quantile(np.vstack(out),[.025,.975],axis=0).T
names=('rk4','discrete','same_rk4','same_discrete')
def compute(d):
    src=get(d/'sources.json');need([r['seed'] for r in src]==list(S) and len({r['weights'] for r in src})==3,'three seeds')
    truth=None;by_seed=[];paired=[];vectors={k:[] for k in names}
    with gzip.open(d/'scores.jsonl.gz','rt') as stream:
        for r in src:
            s=r['seed'];h=r['host'];dev=r['dev']
            need(h in H and (s==42 or h==('48' if s==13 else '56')) and r['gpu']==('5090' if h=='48' else '4090'),'allocation')
            need(r['active']==[28159504,29732368] and r['first_grad']>0 and r['first_change']>0 and r['updates']==3000,'training')
            steps=[2250,2500,2750,3000]
            need(all(0<=dev[str(t)]<=1719 for t in steps) and r['selected']==max(steps,key=lambda t:dev[str(t)]),'selection')
            ids=[];pred=[];refs=[]
            for j in range(N):
                seed,q,g,y,p,ll,a,b,c,e,n,att=json.loads(next(stream))
                need(seed==s and n==att==48 and len(ll)>1 and all(map(math.isfinite,ll)) and p==ll.index(max(ll)),'scores or budget')
                need(all(type(i)==int and 0<=i<len(ll) for i in [a,b,c,e,y,p]),'indices')
                ids.append((q,g,y,len(ll)));pred.append(p);refs.append([a,b,c,e])
            if truth is None:truth=ids;expected=np.array([x[2] for x in ids])
            need(ids==truth and len(set(x[0] for x in ids))==N,'question pairing')
            z=np.array(pred);right=z==expected;n=int(right.sum());need(n==r['correct'],'correct count')
            by_seed.append(dict(seed=s,gpu=r['gpu'],selected=r['selected'],dev_count=dev[str(r['selected'])],correct=n,errors=N-n,accuracy=n/N,active_early=r['active'][0],active_late=r['active'][1],first_grad=r['first_grad'],first_change=r['first_change'],seconds=r['seconds'],weights=r['weights']))
            for key,base in zip(names,np.array(refs).T,strict=True):
                ref=base==expected;gained=int(sum(ref&~right));lost=int(sum(right&~ref))
                paired.append(dict(seed=s,name=key,reference_correct=int(sum(ref)),instant_correct=n,reference_only=gained,instant_only=lost,flips=int(sum(base!=z)),net=gained-lost,delta=(gained-lost)/N))
                vectors[key].append(ref.astype(float)-right)
        need(not stream.read(),'extra rows')
    vec=[np.stack(vectors[t]).mean(0) for t in names];results=[]
    for key,x,(lo,hi) in zip(names,vec,intervals([x[1] for x in truth],vec),strict=True):
        avg=sum(r['correct'] for r in by_seed)/(N*3)
        results.append(dict(name=key,reference=sum(r['reference_correct'] for r in paired if r['name']==key)/(N*3),instant=avg,delta=float(x.mean()),low=float(lo),high=float(hi)))
    return dict(scores_sha256=sha(d/'scores.jsonl.gz'),sources_sha256=sha(d/'sources.json'),n=6051,groups=1799,draws=10000,resampling_seed=728,by_seed=by_seed,paired=paired,contrasts=results)
def verify(d):
    measured=compute(d);check_summary(measured,get(d/'results.json'))
    for key in ('by_seed','paired','contrasts'):
        with (d/(key+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            for a,b in zip(csv.DictReader(f),measured[key],strict=True):
                check_summary(b,{k:type(v)(a[k]) for k,v in b.items()})
    return measured
if __name__=='__main__':
    d=P(__file__).resolve().parent;verify(d)
    print('Verified 3 instantaneous models, 6051 predictions, 48 stages, 1799 image groups and 10000 draws.')
