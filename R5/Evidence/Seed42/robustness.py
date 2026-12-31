"""Paired option-order outcomes for the six original fits, by device and split."""
import numpy as np
from collections import Counter

def compute(rows,meta,focus,split='test'):
    seeds=(13,21,42)
    keys=sorted(q for q,r in meta.items() if r['split']==split and (split=='test' or int(r['options'])==2))
    methods=('rk4','discrete')
    data=[r for r in rows if r['split']==split]
    src={(r['method'],r['seed'],r['question_id']):r for r in data}
    assert len(keys)==(2017 if split=='test' else 465)
    assert len(data)==len(src)==6*len(keys)
    def field(col):return np.array([[[int(src[m,s,q][col]) for q in keys]for s in seeds] for m in methods],dtype=np.int64)
    orig,after,flip=map(field,('before','after','changed_content'))
    assert all(np.isin(x,[0,1]).all() for x in (orig,after,flip)) and (np.abs(after-orig)<=flip).all()
    skill=np.array([meta[q]['skill'] for q in keys])
    image=np.array([meta[q]['image_group'] for q in keys])
    binary=np.array([int(meta[q]['options'])==2 for q in keys])
    assert (np.abs(after-orig)[:,:,binary]==flip[:,:,binary]).all()
    diff=skill=='Diffusion across membranes'
    assert diff.sum()==9 and (diff&binary).sum()==9 and binary.sum()==(677 if split=='test' else 465)
    allq=np.ones(len(keys),dtype=bool)
    masks={'binary':binary,'diffusion':diff}
    if split=='test':
        trio=np.isin(skill,focus)
        masks={'all':allq,**masks,'longer':~binary,'exclude_diffusion':~diff,'other_binary':binary&~diff,
               'caribbean':skill==focus[0],'planets':skill==focus[1],'three':trio,'other_112':~trio}
        assert trio.sum()==90 and len(set(image))==1799 and len(set(skill))==115
    common=orig[0]*orig[1]
    endpoints={'original':orig,'reordered':after,'both':orig*after,'changed':flip,'retained':after*common,
               'corrected':(1-orig)*after,'lost':orig*(1-after)}
    counts=[];intervals=[]
    for group,mask in masks.items():
        n=int(mask.sum())
        for j,s in enumerate((*seeds,'all')):
            pick=slice(j,j+1) if j<3 else slice(None)
            k=int(common[pick,mask].sum())
            row=dict(split=split,subset=group,seed=s,questions=n,responses=n*(1 if j<3 else 3),common=k)
            for name,z in endpoints.items():
                a,b=z[:,pick,:][:,:,mask].sum(axis=(1,2)).tolist()
                row.update({name+'_rk4':a,name+'_discrete':b,name+'_net':a-b})
            assert row['both_net']==row['original_net']-row['lost_net']==row['reordered_net']-row['corrected_net']
            counts.append(row)
        if split!='test' or group not in ('all','binary','exclude_diffusion','longer','other_binary','other_112'):continue
        # Each image draw retains both orders, both methods and all seed pairs.
        labels,idx=np.unique(image[mask],return_inverse=True)
        g=len(labels)
        names=['original','reordered','both','changed','retained']
        vec=[(endpoints[l][0]-endpoints[l][1])for l in names]
        names+=['gap_change','mean_order','rk4_change','discrete_change']
        vec.extend([vec[1]-vec[0],(vec[1]+vec[0])/2,after[0]-orig[0],after[1]-orig[1]])
        mat=np.column_stack([np.bincount(idx,weights=x[:,mask].sum(0)) for x in (np.ones_like(common),common,*vec)])
        def pct(t):
            denom=np.broadcast_to(t[...,:1],t[...,2:].shape).copy()
            denom[...,4]=t[...,1]
            assert np.all(denom>0)
            return 100*t[...,2:]/denom
        rng=np.random.default_rng(728)
        draws=[]
        for _ in range(100):
            samples=rng.integers(g,size=(100,g))
            weights=np.bincount((samples+g*np.arange(100)[:,None]).ravel(),minlength=100*g).reshape(100,g)
            draws.append(pct(weights@mat))
        bounds=np.column_stack([pct(mat.sum(0)),np.percentile(np.vstack(draws),[2.5,97.5],axis=0).T])
        assert np.isfinite(bounds).all()
        for name,(point,lo,hi) in zip(names,bounds,strict=True):
            intervals.append(dict(subset=group,groups=g,endpoint=name,denominator=k if name=='retained' else 3*n,
                                  estimate_pp=round(float(point),9),lo95=round(float(lo),9),hi95=round(float(hi),9)))
    return counts,intervals

def analyze(pairs,replay,meta,focus,table):
    result=dict(draws=10000,seed=728,rotation=None,reversal=None)
    for label,batch in (('rotation',pairs),('reversal',replay)):
        if batch is None:continue
        test,ci=compute(batch,meta,focus)
        if label=='reversal':
            dev,_=compute(batch,meta,focus,'dev')
            table('reversal_validation',dev)
        assert len(ci)==54 and len(test)==40
        table(label+'_outcomes',test)
        table(label+'_intervals',ci)
        result[label]=dict(outcomes=test,intervals=ci)
    return result
