"""Recompute the fixed-checkpoint contrasts using only projected item scores and NumPy."""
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
def compute(d):
    src=get(d/'sources.json');need(len(src)==24 and len({x['sha256'] for x in src})==24,'source count')
    truth=None;cells={};weights={};summary=[];ref=[];paired=[];totals=[];effects=[];vec=[]
    with gzip.open(d/'scores.jsonl.gz','rt') as stream:
        for batch in src:
            h,m,s,k=[batch[t] for t in ('host','trained','seed','solver')]
            tag=(h,m,s,k);need(h in H and m in A and s in S and k in A and tag not in cells,'condition')
            pin=(batch['step'],batch['weights']);need(weights.setdefault((m,s),pin)==pin,'changed weight')
            ids=[];pred=[];times=[];baseline=[]
            for i in range(N):
                host,train,seed,solver,q,g,y,p,ll,n,steps,ms,base=json.loads(next(stream))
                need((host,train,seed,solver)==tag and n==48 and steps==(12 if k=='rk4' else 48),'budget')
                need(0<ms<3600000 and len(ll)>1 and all(map(math.isfinite,ll)) and p==ll.index(max(ll)) and 0<=y<len(ll),'scores')
                need((m==k and type(base)==int and 0<=base<len(ll)) or (m!=k and base is None),'reference')
                ids.append((q,g,y,len(ll)));pred.append(p);times.append(ms);baseline.append(base)
            if truth is None:truth=ids;expected=np.array([r[2] for r in ids])
            need(ids==truth and len({r[0] for r in ids})==N,'unpaired items')
            z=np.array(pred);cells[tag]=z
            summary.append(dict(host=h,trained=m,seed=s,solver=k,step=pin[0],correct=int(sum(z==expected)),accuracy=float(np.mean(z==expected)),mean_ms=float(np.mean(times))))
            if m==k:
                old=np.array(baseline);ref.append(dict(host=h,trained=m,seed=s,flips=int(sum(z!=old)),net=int(sum(z==expected)-sum(old==expected))))
        need(not stream.read(),'extra rows')
    need(len(weights)==6 and len({p[1] for p in weights.values()})==6,'independent fits')
    for h in H:
        means={}
        for m in A:
            for k in A:
                ys=np.stack([cells[h,m,s,k]==expected for s in S])
                means[m,k]=ys.mean(0)
                totals.append(dict(host=h,trained=m,solver=k,accuracy=float(ys.mean()),correct=int(ys.sum()),responses=3*N))
            for s in S:
                a,b=(cells[h,m,s,k] for k in A);l,r=a==expected,b==expected
                gained=int(sum(l&~r));lost=int(sum(r&~l))
                paired.append(dict(host=h,trained=m,seed=s,gained=gained,lost=lost,flips=int(sum(a!=b)),net=gained-lost,delta=(gained-lost)/N))
        a,b,c,e=[means[m,k] for m in A for k in A]
        for label,x in [('rk4',a-b),('discrete',c-e),('interaction',(a-b)-(c-e)),('train_rk4',a-c),('train_discrete',b-e)]:
            effects.append(dict(host=h,contrast=label,delta=float(x.mean())));vec.append(x)
    for r,(low,high) in zip(effects,intervals([r[1] for r in truth],vec),strict=True):r.update(low=float(low),high=float(high))
    return dict(scores_sha256=sha(d/'scores.jsonl.gz'),sources_sha256=sha(d/'sources.json'),n=48408,groups=1799,draws=10000,resampling_seed=728,by_seed=summary,paired=paired,history=ref,cells=totals,contrasts=effects)
def verify(d):
    measured=compute(d);check_summary(measured,get(d/'results.json'))
    for key in ('by_seed','paired','history','cells','contrasts'):
        with (d/(key+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            for a,b in zip(csv.DictReader(f),measured[key],strict=True):
                check_summary(b,{k:type(v)(a[k]) for k,v in b.items()})
    return measured
if __name__=='__main__':
    d=P(__file__).resolve().parent;result=verify(d)
    print('PASS: 24 paired batches, 48 field calls per answer, 48408 predictions, 1799 clusters, 10000 draws')
