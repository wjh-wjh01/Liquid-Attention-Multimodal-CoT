"""Post-hoc paired error analysis for the R5 fixed-checkpoint crossover (CPU only).
Usage: python3 -I -B audit.py
Requires Python >=3.10 and numpy. Default mode only verifies existing evidence.
"""
import sys,csv,gzip,hashlib,json,collections,itertools,statistics,math
import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
E=P.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
D=E/'CrossSolver';G=E/'Subgroups'
writing=sys.argv[1:]==['--export']
if sys.argv[1:] and not writing:raise SystemExit('Unexpected arguments')
def chk(t,msg):
    if not t:raise ValueError(msg)
sys.path[:0]=[str(G),str(D)]
import verify,skills,analyze
from analyze import read,dump
evidence=verify.verify(D)
chk(sha(G/'membership.csv')==analyze.MAP,'question map')
items=[r for r in read(G/'membership.csv') if r['split']=='test']
n=len(items); ix={r['question_id']:i for i,r in enumerate(items)}
nc,comp=analyze.components(items)
gold=np.array([int(r['gold']) for r in items]);L=np.array([r['skill'] for r in items])
labels=sorted(set(L));chk(n==len(ix)==2017 and len(labels)==115,'membership')
H=('48','56');A=('rk4','discrete');S=(13,21,42)
pins={(r['method'],int(r['seed'])):int(r['selected_step']) for r in read(E/'by-seed.csv')}
for r in evidence['by_seed']:chk(r['step']==pins[r['trained'],r['seed']],'selection')
pred={key:np.full(n,-1,dtype=int) for key in itertools.product(H,A,S,A)}
marg={key:np.full(n,np.nan) for key in pred}
with gzip.open(D/'scores.jsonl.gz','rt') as stream:
    for line in stream:
        h,m,s,k,q,g,y,p,ll,nfe,steps,ms,old=json.loads(line)
        i=ix[q];r=items[i];key=h,m,s,k
        chk(y==gold[i] and r['image_group']==g and int(r['options'])==len(ll) and pred[key][i]==-1 and nfe==48,'item identity')
        pred[key][i]=p;z=sorted(ll);marg[key][i]=z[-1]-z[-2]
chk(all((p>=0).all() for p in pred.values()),'coverage')
mapping={(x['host'],x['fixed'],int(x['seed'])):x for x in read(D/'changes-by_seed.csv') if x['axis']=='weights'}
def out(name,rows):
    file=P/(name+'.csv')
    if writing:file.write_bytes(dump(rows))
    saved=read(file)
    for a,b in zip(rows,saved,strict=True):
        chk(a.keys()==b.keys(),name+' keys')
        for k,x in a.items():
            chk(abs(float(x)-float(b[k]))<1e-10 if isinstance(x,(float,np.floating)) else str(x)==b[k],name+' value '+k)
def nums(d,flips):
    gain=int((d==1).sum());loss=int((d==-1).sum());flip=int(flips.sum());net=gain-loss
    return dict(pairs=d.size,changed=flip,gained=gain,lost=loss,wrong_to_wrong=flip-gain-loss,net=net,change_pct=flip*100/d.size,gap_pp=net*100/d.size)
def nets(d):
    return {f'net_{s}':int(d[:,j,:].sum()) for j,s in enumerate(S)}
def categories(z):return skills.profile([z['net_'+str(s)] for s in S])
def make(h,k):
    a,b=[np.stack([pred[h,m,s,k] for s in S]) for m in A]
    return np.stack([(a==gold).astype(int)-(b==gold),a!=b])
ds={};fs={};batches=[];details=[];control=[];alls=[];margins=[]
for h in H:
    for k in A:
        d,f=make(h,k);ds[h,k]=d;fs[h,k]=f
        for j,s in enumerate(S):
            res=nums(d[j],f[j]);target=mapping[h,k,s]
            chk([res[key] for key in ['changed','gained','lost','net']]==[int(target[key]) for key in ['changes','rk4_only','discrete_only','net']],'changes-by-seed')
            batches.append(dict(host=h,inference=k,seed=s,ct_checkpoint=pins['rk4',s],discrete_checkpoint=pins['discrete',s],**res))
            for i in np.where(f[j])[0]:
                r=items[i];v=int(d[j,i])
                details.append(dict(host=h,inference=k,seed=s,question_id=r['question_id'],skill=L[i],topic=r['topic'],gold=gold[i],prediction_CT=pred[h,'rk4',s,k][i],prediction_Discrete=pred[h,'discrete',s,k][i],type={1:'gained',-1:'lost',0:'wrong_to_wrong'}[v],CT_margin=marg[h,'rk4',s,k][i],Discrete_margin=marg[h,'discrete',s,k][i]))
        for m in A:
            for sa,sb in itertools.combinations(S,2):
                a,b=pred[h,m,sa,k],pred[h,m,sb,k]
                control.append(dict(host=h,inference=k,training=m,seed_a=sa,seed_b=sb,changed=int((a!=b).sum()),change_pct=100*(a!=b).mean()))
    ds[h,'both']=np.stack([ds[h,k] for k in A]);fs[h,'both']=np.stack([fs[h,k] for k in A])
    for j,s in enumerate(S):batches.append(dict(host=h,inference='both',seed=s,ct_checkpoint=pins['rk4',s],discrete_checkpoint=pins['discrete',s],**nums(ds[h,'both'][:,j],fs[h,'both'][:,j])))
    for m in A:
        v=np.stack([[marg[h,m,s,k] for s in S] for k in A])
        f=fs[h,'both'].astype(bool);d=ds[h,'both']
        margins.append(dict(host=h,training=m,**{key:float(np.median(v[mask])) for key,mask in [('changed',f),('unchanged',~f),('gain',d==1),('loss',d==-1),('wrong_change',f&(d==0))]}))
    for k in (*A,'both'):
        d=ds[h,k].reshape(-1,3,n);f=fs[h,k].reshape(-1,3,n)
        for name,mask in [('all',np.ones(n,dtype=bool)),('two_skills',np.isin(L,[skills.PLANETS,skills.ISLANDS])),('other_113',~np.isin(L,[skills.PLANETS,skills.ISLANDS])),('ge10',np.isin(L,[z for z in labels if (L==z).sum()>=10])),('ge10_ex_two',np.isin(L,[z for z in labels if (L==z).sum()>=10 and z not in (skills.PLANETS,skills.ISLANDS)])),('matched',np.array([int(r['train_count'])>0 for r in items])),('unmatched',np.array([int(r['train_count'])==0 for r in items]))]:
            u=d[:,:,mask];w=f[:,:,mask]
            alls.append(dict(host=h,inference=k,subset=name,n=int(mask.sum()),**nums(u,w),**nets(u),unique_changed=int((w>0).any((0,1)).sum()),gained_every_repeat=int((u==1).all((0,1)).sum()),lost_every_repeat=int((u==-1).all((0,1)).sum())))
out('seed',batches);out('changed_pairs',details);out('same_training_across_seeds',control);out('subsets',alls);out('margins',margins)
tabs=[];one=[];summary=[]
for h in H:
    for k in ('both',*A):
        d=ds[h,k].reshape(-1,3,n);f=fs[h,k].reshape(-1,3,n);rows=[]
        for z in labels:
            mask=L==z;u=d[:,:,mask];w=f[:,:,mask];g=comp[mask]
            counts=[int(u[:,:,g==t].sum()) for t in np.unique(g)]
            r=dict(host=h,inference=k,skill=z,n=int(mask.sum()),**nums(u,w),**nets(u),unique_changed=int(w.any((0,1)).sum()),same_item_gain_all=int((u==1).all((0,1)).sum()),same_item_loss_all=int((u==-1).all((0,1)).sum()),components=len(counts),p=skills.test(counts))
            r['profile']=categories(r);rows.append(r)
            for j,seed in enumerate(S):
                one.append(dict(host=h,inference=k,skill=z,n=r['n'],seed=seed,**nums(u[:,j],w[:,j])))
        skills.adjust(rows,'holm_115')
        for row in rows:row['p']=float(row['p'])
        tabs.extend(rows)
        for minimum in (1,10):
            rr=[r for r in rows if r['n']>=minimum]
            c=collections.Counter(r['profile'] for r in rr)
            summary.append(dict(host=h,inference=k,minimum_n=minimum,skills=len(rr),**{a:c[a] for a in skills.PROFILES},min_Holm=min(r['holm_115'] for r in rr),significant=sum(r['holm_115']<.05 for r in rr)))
out('skills',tabs);out('skill_seed',one);out('consistency',summary)
# Summaries of selected subsets. When both inference strata are used, first average within the same question.
sel=np.array([int(r['train_count'])>0 for r in items]); two=np.isin(L,[skills.PLANETS,skills.ISLANDS])
masks={'all_questions':np.ones(n,dtype=bool),'two_skills':two,'other_113':~two,'matched':sel,'unmatched':~sel,
       'two_matched':sel&two,'two_unmatched':(~sel)&two,'remaining_matched':sel&~two,'remaining_unmatched':(~sel)&~two}
extra=[]
for name,mask in masks.items():
    val=[];rows=[]
    for h in H:
        u=ds[h,'both'][:,:,mask];w=fs[h,'both'][:,:,mask]
        r=dict(host=h,subset=name,n=int(mask.sum()),**nums(u,w),**nets(u))
        val.append(u.mean((0,1)))
        rows.append(r)
    # Conditional image-cluster interval. Avoid inferential claims for tiny cells.
    groups,idx=np.unique([r['image_group'] for i,r in enumerate(items) if mask[i]],return_inverse=True)
    g=len(groups)
    if g>=10:
        mat=np.zeros((g,3));np.add.at(mat,idx,np.column_stack([np.ones(mask.sum()),*val]))
        draw=np.random.default_rng(728);allv=[]
        for _ in range(100):
            z=draw.integers(0,g,size=(100,g))
            cnt=np.bincount((z+np.arange(100)[:,None]*g).ravel(),minlength=g*100).reshape(100,g)
            res=cnt@mat;allv.append(res[:,1:]/res[:,:1])
        intervals=np.quantile(np.vstack(allv),[.025,.975],axis=0).T*100
    for i,row in enumerate(rows):
        row.update(image_groups=g,low95_pp=intervals[i,0] if g>=10 else '',high95_pp=intervals[i,1] if g>=10 else '')
        extra.append(row)
out('template_skill_overlap',extra)
repeats=[]
for h in H:
    for i in range(n):
        a=ds[h,'both'][:,:,i]
        f=fs[h,'both'][:,:,i].astype(bool)
        if not f.any():continue
        chk(not (((a==1).any(0))&((a==-1).any(0))).any(),'opposite within seed')
        repeats.append(dict(host=h,question_id=items[i]['question_id'],skill=L[i],changed_seeds=int(f.any(0).sum()),flips=int(f.sum()),both_directions=int((a>0).any() and (a<0).any()),**{k+'_'+str(s):('gain' if a[t,j]==1 else 'loss' if a[t,j]==-1 else 'wrong' if f[t,j] else 'same')for t,k in enumerate(A) for j,s in enumerate(S)}))
out('item_recurrence',repeats)

audit={'test_n':n,'skills':len(labels),'components':nc,'rows':len(details),'direction':'RK4-trained minus Discrete-trained','devices':{}}
for h in H:
    skills_all=[r for r in tabs if r['host']==h and r['inference']=='both']
    robust={z for z in labels if all(r['profile']=='higher_all' for r in tabs if r['host']==h and r['skill']==z and r['inference'] in A)}
    chk(robust=={skills.PLANETS,skills.ISLANDS},'unexpected cross-seed profile')
    chk(not any(x['significant'] for x in summary),'review skill tests')
    pool={r['subset']:r for r in extra if r['host']==h}
    chk(sum(r['changed'] for r in skills_all)==pool['all_questions']['changed']==sum(r['host']==h for r in details),'agreement')
    chk(sum(pool[k]['net'] for k in ['two_unmatched','matched','remaining_unmatched'])==pool['all_questions']['net'],'disjoint groups')
    chk(all(sum(r['net_'+str(s)] for r in skills_all)==pool['all_questions']['net_'+str(s)] for s in S),'seed totals')
    f=lambda x:round(float(x),8) if isinstance(x,(float,np.floating)) else x
    audit['devices'][h]=dict(
        subsets={k:{key:f(val) for key,val in row.items()} for k,row in pool.items()},
        controls={m:f(statistics.mean(t['change_pct'] for t in control if t['host']==h and t['training']==m)) for m in A},
        profiles=next(r for r in summary if r['host']==h and r['inference']=='both' and r['minimum_n']==1),
        both_directions=sum(r['both_directions'] for r in repeats if r['host']==h),
        changed_ids=sum(r['host']==h for r in repeats),
        consistent=sorted(robust),skills={r['skill']:[r[t] for t in ('n','gained','lost','wrong_to_wrong','net','net_13','net_21','net_42')] for r in skills_all})
chk(len(details)==2091 and len(tabs)==690 and len(one)==2070 and len(repeats)==737,'record counts')
file=P/'summary.json'
if writing:file.write_text(json.dumps(audit,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
verify.check_summary(audit,json.loads(file.read_bytes()))
if not writing:verify.check_summary(audit,json.loads((E/'results.json').read_bytes())['answer_variation'])
print('PASS: 48,408 predictions, 2,091 changed pairs, 24 seed-pair references, 115 skills, image/template blocks and 10,000 grouped draws')
