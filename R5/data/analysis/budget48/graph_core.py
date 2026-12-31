"""Task and drive from the R2 graph experiment."""
import numpy as np
N=16
SEEDS=(13,21,42)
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

