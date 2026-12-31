"""Recompute paired accuracy and repeatability from per-question scores without a model."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,gzip,json,math,statistics
import numpy as np
M=('rk4','discrete')
S=(13,21,42)
N=(8,16,20,24,28,32,36,40,48)
NEW=(20,28,36)
KEYS=('formal','pass1','pass2')+tuple('nfe'+str(n) for n in N)
def need(x,msg):
    if not x:raise ValueError(msg)
def close(x,y):
    need(math.isclose(float(x),float(y),rel_tol=0,abs_tol=2e-11),('numeric mismatch',x,y))
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bootstrap(groups,values):
    labels,idx=np.unique(groups,return_inverse=True)
    g=len(labels);need(g==1799 and len(groups)==2017,'test groups')
    z=np.column_stack([np.ones(len(idx)),*values])
    mat=np.zeros((g,z.shape[1]));np.add.at(mat,idx,z)
    rng=np.random.default_rng(728);out=[]
    for i in range(0,10000,128):
        draw=rng.integers(0,g,size=(min(128,10000-i),g))
        r=mat[draw].sum(axis=1);out.append(r[:,1:]/r[:,0:1])
    return np.quantile(np.vstack(out),[.025,.975],axis=0).T
def compute(d,record,write=False):
    def output(name,rows):
        p=d/name
        if write:
            with p.open('x',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        actual=read(p)
        need(len(actual)==len(rows) and list(actual[0])==list(rows[0]),name)
        for a,b in zip(actual,rows,strict=True):
            for k,v in b.items():
                if type(v)==float:close(a[k],v)
                else:need(a[k]==str(v),(name,k))
    official={(q['method'],int(q['seed']),q['question_id']):q for q in read(d.parent/'answers.csv') if q['method'] in M}
    need(len(official)==12102,'primary coverage')
    details={(r['method'],r['seed']):r for r in record['details']}
    digest=sha(d/'scores.jsonl.gz')
    if not write:need(record['repeat_grid']['scores_sha256']==digest,'question file changed')
    data={};order=None;source=read(d/'sources.csv');by_seed=[]
    need(len(source)==72 and len({r['sha256'] for r in source})==72,'projection inventory')
    with gzip.open(d/'scores.jsonl.gz','rt') as f:
        for ref in source:
            m,s,k=ref['method'],int(ref['seed']),ref['condition']
            need(m in M and s in S and k in KEYS and (m,s,k) not in data,'duplicate cell')
            n=int(k[3:]) if k.startswith('nfe') else 48
            need(int(ref['selected'])==details[m,s]['selected_step'] and int(ref['calls'])==n,'checkpoint or calls')
            if k=='formal':need(ref['sha256']==details[m,s]['predictions_sha256'],'formal digest')
            seq=[];choices=[];correct=[];scores=[];times=[]
            for i in range(2017):
                method,seed,key,qid,g,y,p,v,t=json.loads(next(f))
                a=official[m,s,qid]
                need((method,seed,key)==(m,s,k) and (a['image_group'],int(a['answer']))==(g,y),'unpaired question')
                need(len(v)>=2 and all(math.isfinite(u) for u in v) and 0<=y<len(v) and p==v.index(max(v)) and 0<t<3600000,'score, choice or timing')
                if k=='formal':need(p==int(a['prediction']),'formal answer changed')
                seq.append((qid,g,y,len(v)));choices.append(p);correct.append(int(p==y));scores.append(v);times.append(t)
            if order is None:order=seq
            need(seq==order and len(set(r[0] for r in seq))==2017,'order or ID')
            data[m,s,k]=(np.array(choices),np.array(correct),scores)
            by_seed.append(dict(method=m,seed=s,condition=k,calls=n,correct=sum(correct),n=2017,accuracy=sum(correct)/2017,median_ms=statistics.median(times)))
        need(not f.readline(),'unexpected trailing data')
    output('by-seed.csv',by_seed)
    pairs=[('pass2','pass1'),('pass1','nfe48'),('pass1','formal'),('nfe48','formal')]
    diffs=[];summary=[];changed=[]
    for left,right in pairs:
        for m in M:
            totals=[]
            for s in S:
                a,y,u=data[m,s,left];b,z,v=data[m,s,right]
                mask=a!=b;delta=y-z
                errs=[max(abs(t-r) for t,r in zip(i,j,strict=True)) for i,j in zip(u,v,strict=True)]
                result=dict(method=m,seed=s,left=left,right=right,n=2017,flips=int(mask.sum()),gained=int((delta>0).sum()),lost=int((delta<0).sum()),identical=sum(x==0 for x in errs),maxAbs=max(errs))
                totals.append(result);diffs.append(result)
                for i in np.flatnonzero(mask):
                    q,g,answer,_=order[i]
                    changed.append(dict(method=m,seed=s,left=left,right=right,question=q,answer=answer,left_choice=int(a[i]),right_choice=int(b[i]),max_diff=errs[i]))
            row=dict(method=m,left=left,right=right)
            for key in ('n','flips','gained','lost','identical'):row[key]=sum(v[key] for v in totals)
            row.update(maxAbs=max(v['maxAbs'] for v in totals),delta=(row['gained']-row['lost'])/row['n'])
            summary.append(row)
    output('repeat-by-seed.csv',diffs);output('disagreements.csv',changed);output('repeat.csv',summary)
    def gap(k):
        return np.array([data['rk4',s,k][1]-data['discrete',s,k][1] for s in S])
    grid=['nfe'+str(n) for n in N]
    vals=[gap(k).mean(axis=0) for k in grid]
    ci=bootstrap([x[1] for x in order],vals)
    curve=[]
    for n,k,arr,(lo,hi) in zip(N,grid,vals,ci,strict=True):
        a,b=(sum(int(data[m,s,k][1].sum()) for s in S)/6051 for m in M)
        net=gap(k).sum(axis=1).tolist();close(a-b,arr.mean())
        curve.append(dict(nfe=n,rk4=a,discrete=b,delta=a-b,low=float(lo),high=float(hi),seed13=net[0],seed21=net[1],seed42=net[2],source='followup' if n in NEW else 'previous'))
    output('budget.csv',curve)
    gaps={k:int(gap(k).sum()) for k in ('formal','pass1','pass2','nfe48')}
    close(gaps['formal']*100/6051,record['contrasts']['rk4 - discrete']['delta_pp'])
    result=dict(scores_sha256=digest,additional_batches=30,additional_predictions=60510,previous_batches=36,formal_fits=6,groups=1799,questions=2017,seeds=list(S),draws=10000,bootstrap_seed=728,repeat=summary,curve=curve,net=gaps)
    if not write:
        for key,val in result.items():
            if key=='curve':
                for x,y in zip(val,record['repeat_grid'][key],strict=True):
                    for field,v in x.items():
                        if type(v)==float:close(y[field],v)
                        else:need(y[field]==v,field)
            else:need(record['repeat_grid'][key]==val,key)
        print('Verified 60,510 additional predictions, 36 earlier grid batches, six formal references, all repeat contrasts and nine paired 10,000-draw intervals.')
    return result
if __name__=='__main__':
    d=Path(__file__).resolve().parent
    compute(d,json.loads((d.parent/'results.json').read_bytes()))
