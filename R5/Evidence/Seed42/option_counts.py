"""Paired order diagnostics on test predictions only. No training or selection."""
import numpy as np
from collections import defaultdict
S=(13,21,42)
MAG='Compare magnitudes of magnetic forces'
CAR='Identify and select countries of the Caribbean'
def components(images,templates):
    parent=list(range(len(images)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for vector in (images,templates):
        ids={}
        for i,name in enumerate(vector):parent[root(i)]=root(ids.setdefault(name,i))
    return np.unique([root(i) for i in range(len(parent))],return_inverse=True)[1]
def bootstrap(ids,cols,formula,scope):
    u,i=np.unique(ids,return_inverse=True);n=len(u)
    mat=np.column_stack([np.bincount(i,weights=c,minlength=n) for c in cols])
    point=formula(mat.sum(0,keepdims=True))
    rng=np.random.default_rng(728);samples=defaultdict(list)
    for _ in range(100):
        ix=rng.integers(n,size=(100,n))
        w=np.bincount((ix+n*np.arange(100)[:,None]).ravel(),minlength=100*n).reshape(100,n)
        for k,v in formula(w@mat).items():samples[k].extend(v)
    out=[]
    for k,val in point.items():
        assert len(samples[k])==10000 and np.isfinite(samples[k]).all()
        lo,hi=np.percentile(samples[k],[2.5,97.5])
        out.append(dict(subset=scope,groups=n,metric=k,estimate_pp=round(float(val[0]),9),lo95=round(float(lo),9),hi95=round(float(hi),9)))
    return out
def counts(batch,meta,label,table,reference):
    qs=sorted((q for q in meta if meta[q]['split']=='test'),key=int)
    assert len(qs)==2017
    src={(r['question_id'],r['seed'],r['method']):r for r in batch if r['split']=='test'}
    assert len(src)==12102
    def val(k):return np.array([[[src[q,s,m][k] for m in ('rk4','discrete')]for s in S] for q in qs],dtype=np.int64)
    def col(k):return np.array([meta[q][k] for q in qs])
    opt=col('options').astype(int);image=col('image_group');skill=col('skill');template=col('template_id')
    match=col('train_count').astype(int)>0
    bi=opt==2;lg=opt>=3;mag=skill==MAG;car=skill==CAR
    assert [int((opt==k).sum())for k in range(2,6)]==[677,532,770,38]
    assert len(set(skill[bi]) & set(skill[lg]))==9 and len(set(skill[lg]))==68
    assert mag.sum()==78 and np.all(opt[mag]==3) and match[mag].all() and len(set(template[mag]))==36
    assert car.sum()==45 and np.all(opt[car]==4) and match[car].sum()==1
    x,y,change=map(val,['before','after','changed_content'])
    yes=x.prod(2);no=(1-x).prod(2)
    cols=dict(original=x,reordered=y,both=x*y,changed=change,corrected=(1-x)*y,lost=x*(1-y),retained=yes[:,:,None]*y,recovered=no[:,:,None]*y)
    diff={k:z[:,:,0]-z[:,:,1] for k,z in cols.items()}
    assert np.array_equal(diff['reordered']-diff['original'],diff['corrected']-diff['lost'])
    def describe(name,m,tag=''):
        group=[]
        for j,s in enumerate((*S,'all')):
            pick=slice(j,j+1) if j<3 else slice(None)
            row=dict(subset=name,skill=tag,seed=s,questions=int(m.sum()),responses=int(yes[m,pick].size),
                     matched_templates=int(match[m].sum()),common=int(yes[m,pick].sum()),common_wrong=int(no[m,pick].sum()))
            for k,z in cols.items():
                a,b=map(int,z[m,pick].sum((0,1)))
                row.update({k+'_rk4':a,k+'_discrete':b,k+'_net':a-b})
            row['gap_change_net']=row['reordered_net']-row['original_net']
            group.append(row)
        return group
    scopes={'all':opt>0,'binary':bi,'longer':lg,'3':opt==3,'4':opt==4,'5':opt==5,'magnetic':mag,'caribbean':car,
            'no_magnetic':lg&~mag,'no_both':lg&~(mag|car),'longer_matched':lg&match,'longer_unmatched':lg&~match}
    rows=[row for name,m in scopes.items() for row in describe(name,m)]
    ref={(r['subset'],r['seed']):r for r in reference['outcomes']}
    for r in rows:
        if (r['subset'],r['seed']) in ref:
            assert all(r[k]==v for k,v in ref[r['subset'],r['seed']].items() if k!='split')
    per=[r for name in ('binary','longer','3','4','5') for t in sorted(set(skill[scopes[name]])) for r in describe(name,scopes[name]&(skill==t),t)]
    assert len(per)==(124+73)*4
    table(label+'_options',rows);table(label+'_skills_by_options',per)
    def metrics(t):
        n,y0,n0,a,b,c,d,e=t.T
        assert (y0>0).all() and (n0>0).all()
        return dict(reordered=100*b/n,gap_change=100*(b-a)/n,both=100*c/n,retained=100*d/y0,recovered=100*e/n0)
    ci=[]
    for name in ('binary','longer','no_magnetic','no_both'):
        m=scopes[name]
        vals=[np.full(m.sum(),3),yes[m].sum(1),no[m].sum(1)]+[diff[k][m].sum(1) for k in ('original','reordered','both','retained','recovered')]
        ci+=bootstrap(image[m],vals,metrics,name)
    for r in ci:
        if r['subset'] in ['binary','longer'] and r['metric']!='recovered':
            a=next(i for i in reference['intervals'] if i['subset']==r['subset'] and i['endpoint']==r['metric'])
            assert all(abs(a[k]-r[k])<1e-7 for k in ('estimate_pp','lo95','hi95'))
    def interaction(t):
        n,p,q,m,u,v=t.T
        return dict(after_difference=100*(v/m-q/n),change_difference=100*((v-u)/m-(q-p)/n))
    block=[v for m in [bi,lg] for v in [m*3,m*diff['original'].sum(1),m*diff['reordered'].sum(1)]]
    ci+=bootstrap(image,block,interaction,'all_images')
    ids=components(image,template)
    assert len(set(ids))==1587
    ci+=bootstrap(ids,block,interaction,'linked')
    table(label+'_option_intervals',ci)
    return dict(rows=rows,intervals=ci,centres={'magnetic':MAG,'caribbean':CAR},linked_groups=1587,shared_skills=9)
