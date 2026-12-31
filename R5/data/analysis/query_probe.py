"""Frozen-state decoding on R2 graphs. Run from anywhere, outputs under query_results.
The six reasoning parameters see a single final query during each training example.
"""
from pathlib import Path
import json,csv,sys
import numpy as np
import graph_control as g
out=Path(__file__).resolve().parent/'query_results'
out.mkdir(exist_ok=True)
def fit(seed,tr):
    rng=np.random.default_rng(seed)
    w=np.array([-2.,3.,1.,-1.,2.,.4])+rng.normal(0,.15,size=6)
    m=np.zeros(6);v=m.copy();e=1e-4
    pairs=np.concatenate([np.eye(6),-np.eye(6)],axis=1)
    trace=[]
    for i in range(1,161):
        ids=rng.integers(len(tr[1]),size=32)
        b=[u[ids] for u in tr];j=np.arange(len(ids));q=b[-1]
        ww=(w[:,None]+e*pairs)[:,:,None,None]
        z=g.forward(ww,b,'RK4')[:,j,-1,q]
        target=b[2][j,-1,q]
        assert z.shape==(12,32) and target.shape==(32,)
        losses=(np.logaddexp(0.,z)-z*target[None,:]).mean(1)
        grad=(losses[:6]-losses[6:])/(2*e)
        m=.9*m+.1*grad;v=.999*v+.001*grad*grad
        w-=.04*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
        trace.append(np.r_[i,losses.mean(),w])
    return w,np.array(trace)
def write(fn,rows):
    with (out/fn).open('w',encoding='utf8',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
def metrics(y,z):
    tp=np.logical_and(y,z).sum()
    return dict(exact_pct=np.all(y==z,1).mean()*100,micro_f1_pct=200*tp/(y.sum()+z.sum()),recall_pct=100*tp/y.sum())
def main():
    tr,va,te=[g.data(s,n) for s,n in [(7101,320),(7102,64),(7103,256)]]
    y=te[2].astype(bool);d,q=te[3:]
    fits={};scores=[];rows=[];raw={'truth':y,'query':q,'degree':d}
    perm=np.arange(len(y))
    for b in [1,2,3]:
        ix=np.where(d==b)[0];perm[ix]=np.roll(ix,1)
    raw['permutation']=perm
    for seed in g.SEEDS:
        w,trace=fit(seed,tr)
        key=str(seed);raw['optim_'+key]=trace
        h=[g.forward(w[:,None,None,None],spl,'RK4')[0] for spl in [tr,va,te]]
        raw['H_'+key]=h[2]
        queryhat=h[2][np.arange(len(y)),3,q]>0
        querytrue=y[np.arange(len(y)),3,q]
        fits[key]=dict(weights=w.tolist(),query_pct=100*(queryhat==querytrue).mean(),readouts=[])
        for hop in range(4):
            a,b,c=[t[:,hop,:] for t in h]
            truth=tr[2][:,hop,:]
            mean=a.mean(0)
            coef=np.linalg.solve((a-mean).T@(a-mean)+np.eye(16),(a-mean).T@(truth-truth.mean(0)))
            intercept=truth.mean(0)-mean@coef
            def read(X):return X@coef+intercept
            val=read(b)
            grid=np.arange(1,20)/20.
            j=np.argmax([((val>r)==va[2][:,hop,:]).all(1).mean() for r in grid])
            thr=grid[j]
            fits[key]['readouts'].append(dict(hop=hop+1,threshold=float(thr)))
            raw['coef_'+key+'_'+str(hop+1)]=coef;raw['bias_'+key+'_'+str(hop+1)]=intercept
            for control,z in [('state',read(c)>thr),('shift',read(c[perm])>thr),('start',read((te[1]*2-1)*6)>thr),('sign',c>0)]:
                for deg,ix in [('all',np.ones(len(y),bool))]+[(str(u),d==u) for u in [1,2,3]]:
                    scores.append(dict(seed=seed,hop=hop+1,degree=deg,control=control,**metrics(y[ix,hop,:],z[ix])))
                raw[control+'_'+key+'_'+str(hop+1)]=z
                if hop==3 and control=='state':
                    for i in range(len(y)):
                        rows.append(dict(seed=seed,graph=i,degree=d[i],query=q[i],query_target=int(querytrue[i]),query_prediction=int(queryhat[i]),exact=int(np.array_equal(z[i],y[i,hop])),predicted=' '.join(map(str,np.flatnonzero(z[i]))),gold=' '.join(map(str,np.flatnonzero(y[i,hop])))))
    write('metrics.csv',scores);write('items.csv',rows)
    summary=[]
    for hop in range(1,5):
        for control in ['state','shift','start','sign']:
            filt=[s for s in scores if s['degree']=='all' and s['hop']==hop and s['control']==control]
            summary.append(dict(hop=hop,control=control,**{k:np.mean([s[k] for s in filt]) for k in ['exact_pct','micro_f1_pct','recall_pct']}))
    write('summary.csv',summary)
    (out/'fits.json').write_text(json.dumps(fits,indent=2))
    np.savez_compressed(out/'readout.npz',**raw)
    print('query pct',[v['query_pct'] for v in fits.values()])
    print('misses',sum(1-r['exact'] for r in rows),'correct among misses',sum(1-r['exact'] for r in rows if r['query_target']==r['query_prediction']))
    print((out/'summary.csv').read_text())
if __name__=='__main__':main()
