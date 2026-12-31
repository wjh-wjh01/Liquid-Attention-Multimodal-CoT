"""New 48-drive experiment on R2's reduced four-hop task, never the 7B evaluation.
Python 3.12, numpy 2.3.5. Run in a fresh directory: python run.py new_run
"""
import sys,hashlib,csv,json,platform,time,math,os
from pathlib import Path
import numpy as np
import graph_core as g
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def write(p,r):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def fixed(w,h,s,r,mode):
    a=2+.6*r/(1+r);b=2.5+.7*r/(1+r)
    if mode=='Discrete':
        c=np.exp(-a/12);d=np.exp(-b/12)
        for _ in range(12):
            u,v=g.drive(w,h,s,r)
            h,s=c*h+(1-c)*u,d*s+(1-d)*v
    elif mode=='RK4':
        def f(h,s):
            u,v=g.drive(w,h,s,r)
            return a*(u-h),b*(v-s)
        for _ in range(3):
            x,y=f(h,s); p,q=f(h+x/6,s+y/6); m,n=f(h+p/6,s+q/6); j,k=f(h+m/3,s+n/3)
            h,s=h+(x+2*p+2*m+j)/18,s+(y+2*q+2*n+k)/18
    else:raise ValueError(mode)
    return h,s
def forward(w,data,mode):
    a,x,_,_,_=data
    h=(x*2-1)[None]*6;s=h*0
    H=[h];S=[s]
    for l in range(4):
        r=(a[:,l]@g.sig(h)[...,None])[...,0]
        h,s=fixed(w,h,s,r,mode)
        H.append(h);S.append(s)
    return np.stack(H[1:],axis=2),np.stack(S[1:],axis=2)
def train(seed,mode,tr,trace):
    rng=np.random.default_rng(seed)
    w=np.array([-2.,3.,1.,-1.,2.,.4])+rng.normal(0,.15,size=6)
    initial=w.copy()
    m=np.zeros(6);v=m.copy();eps=1e-4
    for i in range(1,161):
        ids=rng.integers(len(tr[1]),size=32)
        batch=[u[ids] for u in tr]
        ws=(w[:,None]+eps*np.concatenate([np.eye(6),-np.eye(6)],axis=1))[:,:,None,None]
        z=forward(ws,batch,mode)[0]
        loss=(np.logaddexp(0.,z)-batch[2]*z).mean(axis=(1,2,3))
        grad=(loss[:6]-loss[6:])/(2*eps)
        m=.9*m+.1*grad;v=.999*v+.001*grad*grad
        w-=.04*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
        trace.append(dict(seed=seed,mode=mode,update=i,batch_indices=' '.join(map(str,ids)),loss_central_pair_mean=float(loss.mean()),grad_norm=float(np.linalg.norm(grad)),**{'w'+str(k):x for k,x in enumerate(w)}))
    return initial,w
def verified_call(w,data,mode):
    calls=0;old=g.drive
    def counted(*args):
        nonlocal calls
        calls+=1
        return old(*args)
    try:
        g.drive=counted
        h,s=forward(w,data,mode)
    finally:g.drive=old
    assert calls==48 and np.isfinite(h).all() and np.isfinite(s).all()
    return h[0],s[0],calls
def main(dest):
    dest.mkdir(exist_ok=False)
    tr=g.data(7101,320);dev=g.data(7102,64);te=g.data(7103,256)
    assert len({digest(x) for a in [tr,dev,te] for x in a[0]})==1920
    A,X,Y,D,Q=te
    for i in range(len(Q)):
        nodes=set(np.flatnonzero(X[i]))
        for l in range(4):
            nodes={v for k in nodes for v in np.flatnonzero(A[i,l,:,k])}
            assert nodes==set(np.flatnonzero(Y[i,l]))
    configs={};ts=[];trace=[];preds=[];stats=[];archive={'adj':A.astype('uint8'),'initial_node':X.argmax(1),'truth':Y.astype('uint8'),'degree':D,'query':Q}
    modes=['RK4','Discrete'];perf={};cost={}
    for seed in g.SEEDS:
        w={};inits={}
        for mode in modes:
            now=time.perf_counter()
            init,v=train(seed,mode,tr,trace)
            print(seed,mode,round(time.perf_counter()-now,2),flush=True)
            w[mode]=v[:,None,None,None];inits[mode]=init
            configs[mode+'_'+str(seed)]={'init':init.tolist(),'final':v.tolist()}
        assert np.array_equal(inits['RK4'],inits['Discrete'])
        assert [r['batch_indices'] for r in trace if r['seed']==seed and r['mode']=='RK4']==[r['batch_indices'] for r in trace if r['seed']==seed and r['mode']=='Discrete']
        for mode in modes:
            for _ in range(3):forward(w[mode],te,mode)
        for trial in range(20):
            for pos,mode in enumerate(modes[::1 if trial%2==0 else -1]):
                start=time.perf_counter_ns()
                forward(w[mode],te,mode)
                elapsed=(time.perf_counter_ns()-start)/1e6
                ts.append(dict(seed=seed,trial=trial,position=pos,mode=mode,batch_size=len(Q),ms=elapsed))
        for mode in modes:
            key=mode+'_'+str(seed)
            h,s,n=verified_call(w[mode],te,mode)
            archive['H_'+key]=h;archive['S_'+key]=s
            logits=h[:,-1];ok=((h>0)==Y).all(-1)
            q=(logits[np.arange(len(Q)),Q]>0).astype(int)
            gold=Y[np.arange(len(Q)),-1,Q].astype(int);qok=(q==gold)
            perf[mode,seed]=ok[:,-1].astype(float)
            cost[mode,seed]=[r['ms'] for r in ts if r['seed']==seed and r['mode']==mode]
            for i in range(len(Q)):
                preds.append(dict(dataset='reduced_graph_7103',item_id=i,seed=seed,mode=mode,degree=D[i],query_node=Q[i],pred=int(q[i]),gold=int(gold[i]),query_wrong=int(not qok[i]),set_wrong=int(not ok[i,-1]),first_wrong_hop=int(np.argmax(~ok[i])+1) if not ok[i].all() else '',missed_nodes=' '.join(map(str,np.flatnonzero((logits[i]<=0)&(Y[i,-1]>0)))),extra_nodes=' '.join(map(str,np.flatnonzero((logits[i]>0)&(Y[i,-1]==0)))),state_key=key,state_row=i))
            stats.append(dict(mode=mode,seed=seed,params=6,batch=32,updates=160,drive_calls=n,ms_per_768_median=np.median(cost[mode,seed]),query_accuracy_pct=qok.mean()*100,exact_set_pct=100*ok[:,-1].mean(),wrong_queries=int((~qok).sum()),wrong_sets=int((~ok[:,-1]).sum())))
    summary={}
    for mode in modes:
        rows=[r for r in stats if r['mode']==mode]
        summary[mode]={k:float(np.mean([x[k] for x in rows])) for k in ['query_accuracy_pct','exact_set_pct']}
        summary[mode]['ms_per_768_median']=float(np.median([r['ms'] for r in ts if r['mode']==mode]))
        summary[mode].update({k:int(sum(x[k] for x in rows)) for k in ['wrong_queries','wrong_sets']})
    delta=np.mean([perf['RK4',i]-perf['Discrete',i] for i in g.SEEDS],axis=0)*100
    rng=np.random.default_rng(68314);boot=np.zeros(10000)
    for d in [1,2,3]:
        dif=delta[D==d];boot+=rng.choice(dif,size=(10000,len(dif))).mean(axis=1)/3
    summary['paired_set_difference_RK4_minus_Discrete_pp']=float(delta.mean())
    summary['percentile_95_fixed_seeds_pp']=np.percentile(boot,[2.5,97.5]).tolist()
    summary['matched']='trainable coefficients, initial values, training batches, optimization updates and paired drive calls only'
    summary['scope']='Independent six-parameter graph study. CPU timings include H and S collection. No 7B output, matched FLOPs or matched GPU latency.'
    print(summary,flush=True)
    for name,arr in [('train_steps',trace),('timing',ts),('predictions',preds),('per_seed',stats),('all_errors',[r for r in preds if r['query_wrong'] or r['set_wrong']])]:
        if arr:write(dest/(name+'.csv'),arr)
    np.savez_compressed(dest/'states.npz',**archive)
    for name,obj in [('summary',summary),('weights',configs),('environment',dict(python=platform.python_version(),numpy=np.__version__,cpu=platform.processor(),os=platform.system(),seeds=g.SEEDS))]:
        (dest/(name+'.json')).write_text(json.dumps(obj,indent=2),encoding='utf8')
if __name__=='__main__': main(Path(sys.argv[1]))
