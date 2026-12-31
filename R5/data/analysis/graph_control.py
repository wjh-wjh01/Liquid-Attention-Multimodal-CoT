"""Reduced four-hop comparison. This is a separate six-parameter problem.
Run with Python 3.12 and NumPy 2.3.5. No pretrained model or image data are used.
All reported errors and counts refer only to this generated graph task.
"""
import numpy as np, csv, json, time, itertools, math
from pathlib import Path
P=Path(__file__).parent/'graph_results'
P.mkdir(exist_ok=True)
N=16
SEEDS=(13,21,42)
MODES=('RK4','Discrete','Instant')
def csvout(name,rows):
    with (P/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def data(seed,per):
    rng=np.random.default_rng(seed)
    b=np.repeat(np.arange(1,4),per)
    n=len(b)
    # [graph, hop, destination, source]. Each source selects b distinct targets.
    order=rng.random((n,4,N,N)).argsort(axis=2).argsort(axis=2)
    a=(order<b[:,None,None,None]).astype(np.float64)
    x=np.eye(N)[rng.integers(N,size=n)]
    y=[]
    for l in range(4):
        x1=x if l==0 else y[-1]
        y.append(((a[:,l]@x1[:,:,None])[:,:,0]>0).astype(float))
    return a,x,np.stack(y,axis=1),b,rng.integers(N,size=n)

def sig(z):return 1/(1+np.exp(-z))

def drive(w,h,s,r,instant=False):
    v=w[3]+w[4]*r+w[5]*np.tanh(h/4)
    u=w[0]+w[1]*r+w[2]*sig(v if instant else s)
    return u,v

def fixed(w,h,s,r,mode):
    a=2+.6*r/(1+r); b=2.5+.7*r/(1+r)
    if mode=='Discrete':
        c=np.exp(-a/8);d=np.exp(-b/8)
        for _ in range(8):
            u,v=drive(w,h,s,r)
            h,s=c*h+(1-c)*u,d*s+(1-d)*v
    else:
        instant=mode=='Instant'
        def f(h,s):
            u,v=drive(w,h,s,r,instant)
            return a*(u-h),0. if instant else b*(v-s)
        for _ in range(2):
            x,y=f(h,s); p,q=f(h+x/4,s+y/4); m,n=f(h+p/4,s+q/4); j,k=f(h+m/2,s+n/2)
            h,s=h+(x+2*p+2*m+j)/12,s+(y+2*q+2*n+k)/12
    return h,s

def forward(w,data,mode):
    a,x,y,b,query=data
    h=(x*2-1)[None]*6; s=h*0
    outputs=[]
    for l in range(4):
        r=(a[:,l]@sig(h)[...,None])[...,0]
        h,s=fixed(w,h,s,r,mode)
        outputs.append(h)
    return np.stack(outputs,axis=2)

def train(seed,mode,tr):
    rng=np.random.default_rng(seed)
    w=np.array([-2.,3.,1.,-1.,2.,.4])+rng.normal(0,.15,size=6)
    m=np.zeros(6);v=m.copy();eps=1e-4
    for i in range(1,161):
        ids=rng.integers(len(tr[1]),size=32)
        batch=[u[ids] for u in tr]
        ws=(w[:,None]+eps*np.concatenate([np.eye(6),-np.eye(6)],axis=1))[:,:,None,None]
        z=forward(ws,batch,mode)
        loss=(np.logaddexp(0.,z)-batch[2]*z).mean(axis=(1,2,3))
        g=(loss[:6]-loss[6:])/(2*eps)
        m=.9*m+.1*g;v=.999*v+.001*g*g
        w-=.04*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
    return w

# Dormand-Prince 5(4). FSAL within, never across a change of adjacency.
A=[[],[1/5],[3/40,9/40],[44/45,-56/15,32/9],[19372/6561,-25360/2187,64448/6561,-212/729],
   [9017/3168,-355/33,46732/5247,49/176,-5103/18656],
   [35/384,0,500/1113,125/192,-2187/6784,11/84]]
B=[5179/57600,0,7571/16695,393/640,-92097/339200,187/2100,1/40]
def adaptive(w,data,tol):
    adj,x,_,_,_=data
    n=len(x); state=np.stack(((2*x-1)*6,np.zeros_like(x)),axis=1)
    outputs=[]; calls=np.zeros(n,int);rejected=np.zeros(n,int);taus=[]
    for l in range(4):
        r=(adj[:,l]@sig(state[:,0])[:,:,None])[:,:,0]
        a=2+.6*r/(1+r); b=2.5+.7*r/(1+r)
        taus.append(((1/a+1/b)/2).mean(axis=1))
        def f(state,ix):
            h=state[:,0];s=state[:,1]
            u,v=drive(w,h,s,r[ix])
            return np.stack((a[ix]*(u-h),b[ix]*(v-s)),axis=1)
        step=np.ones(n); t=np.zeros(n)
        fsal=f(state,np.arange(n));calls+=1
        for _ in range(100):
            ix=np.where(t<1.-1e-12)[0]
            if len(ix)==0: break
            y=state[ix];dt=step[ix,None,None]
            k=[fsal[ix]]
            for co in A[1:]:
                trial=y+dt*sum(c*z for c,z in zip(co,k) if c)
                k.append(f(trial,ix))
            calls[ix]+=6
            low=y+dt*sum(c*z for c,z in zip(B,k) if c)
            err=np.sqrt((((trial-low)/(tol*(1+np.maximum(abs(y),abs(trial)))))**2).mean(axis=(1,2)))
            good=err<=1
            keep=ix[good]
            rejected[ix[~good]]+=1
            state[keep]=trial[good];fsal[keep]=k[-1][good];t[keep]+=step[keep]
            step[ix]=np.minimum(1-t[ix],step[ix]*np.clip(.9*np.maximum(err,1e-12)**(-.2),.2,5))
        if not np.all(t>=1.-1e-12):raise RuntimeError('unfinished interval')
        outputs.append(state[:,0].copy())
    return np.stack(outputs,axis=1),calls,rejected,np.mean(taus,axis=0)

def assess(state,test,seed,method,calls,rejects,tau):
    adj,x,y,degree,query=test
    pred=state>0; truth=y.astype(bool)
    correct=(pred==truth).all(axis=2)
    hit=(pred==truth)[np.arange(len(x)),3,query]
    for j in range(len(x)):
        yield dict(seed=seed,model=method,graph=j,degree=int(degree[j]),query=int(query[j]),query_hit=int(hit[j]),
            **{'exact'+str(k+1):int(v) for k,v in enumerate(correct[j])},
            terminal_missing=int((truth[j,-1]&~pred[j,-1]).sum()),terminal_extra=int((~truth[j,-1]&pred[j,-1]).sum()),
            calls=int(calls[j]),rejections=int(rejects[j]),mean_tau=tau[j])

def main():
    tr=data(7101,320);dev=data(7102,64);te=data(7103,256)
    all_graphs=[np.packbits(g.astype(bool)).tobytes() for split in [tr,dev,te] for g in split[0]]
    assert len(set(all_graphs))==len(all_graphs)
    rows=[];configs={};timings=[];valrows=[]
    for seed in SEEDS:
        configs[seed]={}
        for mode in MODES:
            t=time.perf_counter()
            w=train(seed,mode,tr)
            W=w[:,None,None,None]
            z=forward(W,te,mode)[0]
            configs[seed][mode]=w.tolist()
            rows.extend(assess(z,te,seed,mode,np.full(len(z),32),np.zeros(len(z)),['']*len(z)))
            print(seed,mode,'fit',time.perf_counter()-t,'terminal',np.mean(((z[:,-1]>0)==te[2][:,-1]).all(axis=1)),flush=True)
            if mode=='RK4':
                grid=np.logspace(-3,0,25)
                costs=[]
                for tol in grid:
                    _,calls,_,_=adaptive(w,dev,tol)
                    costs.append(float(calls.mean()))
                    valrows.append(dict(seed=seed,tolerance=tol,dev_calls=costs[-1]))
                t0=grid[np.argmin(np.abs(np.array(costs)-32))]
                configs[seed]['tolerance']=float(t0)
                zc,calls,rejected,tau=adaptive(w,te,t0)
                rows.extend(assess(zc,te,seed,'DP54',calls,rejected,tau))
                print(seed,'adaptive',t0,calls.mean(),rejected.mean(),flush=True)
        names=list(MODES)+['DP54']
        def predict(mode):
            if mode=='DP54':return adaptive(np.array(configs[seed]['RK4']),te,configs[seed]['tolerance'])[0]
            return forward(np.array(configs[seed][mode])[:,None,None,None],te,mode)[0]
        for name in names:predict(name)
        for rep in range(12):
            for mode in names[rep%4:]+names[:rep%4]:
                start=time.perf_counter();predict(mode);elapsed=time.perf_counter()-start
                timings.append(dict(seed=seed,mode=mode,trial=rep,ms_batch=1000*elapsed))
    csvout('test',rows);csvout('validation',valrows);csvout('timing',timings)
    (P/'weights.json').write_text(json.dumps(configs,indent=2),encoding='utf8')
    for name in names:
        u=[r for r in rows if r['model']==name]
        for key in ['query_hit','exact1','exact2','exact3','exact4','calls']:
            stat=[np.mean([r[key] for r in u if r['seed']==s]) for s in SEEDS]
            print(name,key,np.round(stat,5),np.mean(stat),np.std(stat,ddof=1))
        print('ms',np.median([v['ms_batch'] for v in timings if v['mode']==name]))
        if name=='DP54':
            print('wrong and correct NFE by degree')
            for b in (1,2,3):
                for ok in (0,1):
                    rr=[r for r in u if r['degree']==b and r['exact4']==ok]
                    print(b,ok,len(rr),np.mean([r['calls'] for r in rr]) if rr else None)
if __name__=='__main__':main()

