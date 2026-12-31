"""Validate controls and regenerate aggregate metrics, subgroup counts and uncertainty."""
import numpy as np, csv, json, platform
import graph_control as g
from pathlib import Path
from collections import defaultdict
P=g.P
def main():
    with open(P/'test.csv',encoding='utf8') as f:raw=list(csv.DictReader(f))
    with open(P/'timing.csv',encoding='utf8') as f:times=list(csv.DictReader(f))
    assert len(raw)==9216
    conf=json.loads((P/'weights.json').read_text(encoding='utf8'))
    te=g.data(7103,256)
    A,X,Y,D,Q=te
    # Separate Boolean breadth-first traversal as a ground truth check.
    for idx,x in enumerate(X):
        active=set(np.where(x)[0])
        for l in range(4):
            active={int(v) for u in active for v in np.where(A[idx,l,:,u])[0]}
            assert active==set(np.where(Y[idx,l])[0])
    archive=dict(target=Y,degree=D,query=Q)
    details=[];gaps=[]; strata=[];by={}
    for name in ['RK4','Discrete','Instant','DP54','Tight']:
        masks=[];failure=[];calls=[];qhit=[];count=[]
        for seed in g.SEEDS:
            args=conf[str(seed)]
            w=np.array(args[name if name in g.MODES else 'RK4'])
            val=[t for t in raw if t['model']==name and int(t['seed'])==seed]
            if name in g.MODES:
                h=g.forward(w[:,None,None,None],te,name)[0]
                nfe=np.ones(len(X),int)*32; tau=np.full(len(X),np.nan)
            else:
                h,nfe,rejected,tau=g.adaptive(w,te,args['tolerance'] if name=='DP54' else 1e-6)
                assert np.array_equal(nfe,28+6*((nfe-28)//6))
            archive[name+'_'+str(seed)]=h
            hit=((h>0)==Y).all(axis=-1)
            qry=((h>0)==Y)[np.arange(len(X)),3,Q]
            assert np.isfinite(h).all()
            if name!='Tight':
                assert len(val)==768 and np.array_equal(nfe,[int(r['calls']) for r in val])
                assert np.array_equal(hit,[[int(r['exact'+str(i)]) for i in range(1,5)] for r in val])
                assert np.array_equal(qry,[int(r['query_hit']) for r in val])
            masks.append(hit.astype(float));calls.append(nfe);qhit.append(qry)
            failure.append(int((~hit[:,-1]&qry).sum()))
            if name=='DP54':
                for b in (1,2,3):
                    w0=D==b
                    for ok in (0,1):
                        m=w0&(hit[:,-1]==ok)
                        strata.append(dict(seed=seed,degree=b,exact=ok,n=int(m.sum()),
                            nfe_mean=float(nfe[m].mean()) if m.any() else None,
                            nfe_median=float(np.median(nfe[m])) if m.any() else None,
                            nfe_p10=float(np.quantile(nfe[m],.1)) if m.any() else None,
                            nfe_p90=float(np.quantile(nfe[m],.9)) if m.any() else None,
                            mean_tau=float(tau[m].mean()) if m.any() else None,
                            corr_tau_nfe=float(np.corrcoef(tau[w0],nfe[w0])[0,1]) if np.ptp(nfe[w0]) and np.ptp(tau[w0]) else None))
        m=np.array(masks);by[name]=m[:,:,-1].mean(0)
        dt=[float(v['ms_batch']) for v in times if v['mode']==name]
        details.append(dict(name=name,hop1=100*m[:,:,0].mean(),hop2=100*m[:,:,1].mean(),hop3=100*m[:,:,2].mean(),
                hop4=100*m[:,:,3].mean(),sd4=100*m[:,:,3].mean(1).std(ddof=1),query_pct=100*np.mean(qhit),
                missed_sets=int((1-m[:,:,3]).sum()),correct_query_missed_set=sum(failure),nfe=np.mean(calls),
                median_ms=np.median(dt) if dt else None))
        print(details[-1],flush=True)
    np.savez_compressed(P/'states.npz',**archive)
    # Paired stratified bootstrap across whole test graphs, averaging paired seeds first.
    rng=np.random.default_rng(8501)
    idx=rng.integers(0,256,(10000,3,256),dtype=np.int32)+np.arange(3,dtype=np.int32)[None,:,None]*256
    for name in ['Discrete','Instant','DP54','Tight']:
        z=100*(by['RK4']-by[name])
        limits=np.percentile(z[idx].mean((1,2)),[2.5,97.5])
        gaps.append(dict(contrast='RK4 minus '+name,gap=z.mean(),lo=limits[0],hi=limits[1]))
    print(gaps)
    g.csvout('summary',details);g.csvout('bootstrap',gaps);g.csvout('strata',strata)
    print([x for x in strata if x['degree']==3])
    print('environment',platform.python_version(),np.__version__,platform.processor())
    print('terminal target proportion',Y[:,-1].mean(),[float(Y[D==b,-1].mean()) for b in (1,2,3)])
if __name__=='__main__':main()

