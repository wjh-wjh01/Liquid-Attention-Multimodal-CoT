"""Test-only post hoc checks. The two skills selected on rotation stay fixed for reversal."""
from pathlib import Path
import sys,hashlib
import numpy as np
from option_counts import MAG,CAR,S,bootstrap
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'Subgroups'))
from analyze import components
def compute(batch,meta,label,table,rows,reference):
    base=Path(__file__).resolve().parent
    digest=hashlib.sha256((base/'template_map.csv').read_bytes()).hexdigest()
    assert digest=='49437bb79e5f2eb2b6fc4896de31c28b3ccb56147e3cd2e5a87ee22fb21dbef8'
    records=rows('Seed42/template_map.csv')
    keys={r['question_id']:r for r in records}
    qs=sorted((q for q in meta if meta[q]['split']=='test'),key=int)
    assert len(qs)==len(keys)==len(records)==2017 and keys.keys()==set(qs)
    src={(r['question_id'],r['seed'],r['method']):r for r in batch if r['split']=='test'}
    assert len(src)==12102
    def col(k):return np.array([meta[q][k] for q in qs])
    def val(k):return np.array([[[src[q,s,m][k] for m in ('rk4','discrete')]for s in S]for q in qs],dtype=int)
    def flag(k):return np.array([int(keys[q][k]) for q in qs])
    gold=col('gold').astype(int);skill=col('skill');opt=col('options').astype(int)
    tpl=col('template_id');image=col('image_group');pair=col('static_pair')
    a=val('original_slot')-1;b=val('mapped')-1
    x=val('before');y=val('after');delta=y[:,:,0]-y[:,:,1]
    assert np.array_equal(x,a==gold[:,None,None]) and np.array_equal(y,b==gold[:,None,None])
    mag=skill==MAG;car=skill==CAR;long=opt>=3;rest=long&~(mag|car)
    orig=flag('original_count')>0;seen=flag(label+'_count')>0;bag=flag('unordered')>0
    assert np.array_equal(orig,col('train_count').astype(int)>0) and ((~(orig|seen))|bag).all()
    assert np.array_equal(flag('original_mode'),np.array([int(s or -1) for s in col('train_mode')]))
    shared=set(skill[rest&orig])&set(skill[rest&~orig])
    common=rest&np.isin(skill,sorted(shared))
    scopes={'longer':long,'magnetic':mag,'caribbean':car,'no_both':rest,'shared_skills':common}
    sub=[];by_skill=[]
    def counts(g,h,z):
        d=delta[z];q=int(z.sum());net=int(d.sum())
        w=int((d==1).sum());l=int((d==-1).sum())
        assert net==w-l
        return dict(subset=g,stratum=h,questions=q,skills=len(set(skill[z])),trials=3*q,
                    original_net=int((x[z,:,0]-x[z,:,1]).sum()),net=net,rk4_only=w,discrete_only=l,
                    seed13=int(d[:,0].sum()),seed21=int(d[:,1].sum()),seed42=int(d[:,2].sum()),
                    rk4_correct=int(y[z,:,0].sum()),discrete_correct=int(y[z,:,1].sum()))
    masks={'all':long,'original':orig,'presented':seen,'unordered':bag,'familiar_stem':col('known_stem')=='1'}
    for k in ('original','presented','unordered'):masks['no_'+k]=~masks[k]
    masks['neither']=~orig&~seen
    for g,mask in scopes.items():
        for k,h in masks.items():sub.append(counts(g,k,mask&h))
    for name in sorted(set(skill[long])):
        for k,h in masks.items():by_skill.append(counts(name,k,long&(skill==name)&h))
    group={(r['subset'],r['stratum']):r for r in sub}
    for r in reference['rows']:
        if r['seed']=='all' and r['subset'] in scopes:
            u=group[r['subset'],'all']
            assert [u[k]for k in ('questions','original_net','net')]==[r[k]for k in ('questions','original_net','reordered_net')]
    signs=[int(np.sign(r['net']))for r in by_skill if r['stratum']=='all' and r['subset'] not in (MAG,CAR)]
    assert len(signs)==66
    # Collapse before sampling, preserving item, seed and method pairing across all strata.
    n,idx=components([meta[q] for q in sorted(qs)])
    lookup=dict(zip(sorted(qs),idx));ids=np.array([lookup[q]for q in qs]);assert n==1587
    des=[(g,k,region,t)for k,t in [('original',orig),('presented',seen),('unordered',bag)] for g,region in [('longer',long),('no_both',rest)]]
    columns=[a0 for g,k,region,t in des for z in (region&t,region&~t) for a0 in (3*z,delta.sum(1)*z)]
    def formula(mat):
        out={}
        for j,(g,k,_,_) in enumerate(des):
            a0,b0,c0,d0=mat[:,4*j:4*j+4].T
            assert min(a0.min(),c0.min())>0
            u=100*b0/a0;v=100*d0/c0
            for r,val0 in [('match',u),('unmatched',v),('contrast',u-v)]:out[(g,k,r)]=val0
        return out
    intervals=bootstrap(ids,columns,formula,'all')
    for v in intervals:v['subset'],v['key'],v['metric']=v['metric']
    pref=[];static=[];summary=[]
    for order,pred,mat in [('original',a,x),(label,b,y)]:
        mode=flag(order+'_mode')
        assert ((mode<opt)&(mode>=-1)).all()
        for g in ('magnetic','caribbean','no_both','longer'):
            for kind,crit in [('conflict',(mode>=0)&(mode!=gold)),('agree',mode==gold),('undefined',mode<0)]:
                z=scopes[g]&crit
                for j,m in enumerate(('rk4','discrete')):
                    pref.append(dict(order=order,subset=g,condition=kind,method=m,questions=int(z.sum()),trials=3*int(z.sum()),
                          modal_choices=int((pred[z,:,j]==mode[z,None]).sum()) if kind!='undefined' else None,correct=int(mat[z,:,j].sum())))
        pairs=sorted(set(pair[mag])-{''});assert len(pairs)==21
        for ident in pairs:
            z=pair==ident
            assert z.sum()==2 and mag[z].all() and len(set(tpl[z]))==1 and len(set(image[z]))==len(set(gold[z]))==2
            for i,s in enumerate(S):
                static.append(dict(pair=ident,order=order,seed=s,rk4_both=int(mat[z,i,0].prod()),discrete_both=int(mat[z,i,1].prod())))
        for m in ('rk4','discrete'):
            ns=[sum(t[m+'_both'] for t in static if t['order']==order and t['seed']==s)for s in S]
            info=next(u for u in pref if u['order']==order and u['subset']=='magnetic' and u['condition']=='conflict' and u['method']==m)
            summary.append(dict(info,by_seed=ns,both=sum(ns)))
    templates=len(set(tpl[mag&(pair!='')]))
    assert templates==17 and (mag&(pair!='')).sum()==42
    for name,data in [('templates',sub),('template_skills',by_skill),('template_intervals',intervals),('training_mode',pref),('magnetic_pairs',static)]:
        table(label+'_'+name,data)
    return dict(map_sha256=digest,subsets=sub,intervals=intervals,magnetic=summary,pair_templates=templates,
                other_skills=[signs.count(i) for i in (1,-1,0)])
