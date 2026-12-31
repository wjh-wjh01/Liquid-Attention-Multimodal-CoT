"""Secondary, overlapping restrictions. Hold the two labels fixed across all method pairs."""
from collections import Counter
from itertools import combinations
import numpy as np

def run(panel,methods,sk,boot,extra,weights):
    items,_,hits,components=panel
    need=sk.need
    labs=np.array([r['skill']for r in items])
    images=np.array([r['image_group'] for r in items])
    counts=Counter(labs)
    qids=[r['question_id']for r in items]
    need(len(set(qids))==len(items)==2017 and len(counts)==115 and len(set(components))==1587,'stability universe')
    focal=(sk.PLANETS,sk.ISLANDS)
    size=np.array([counts[x] for x in labs])
    keep=size>=2
    chosen=np.isin(labs,focal)
    other=keep&~chosen
    need([counts[k] for k in focal]==[36,45] and np.all(keep[chosen]),'fixed exclusions')
    scopes=[('at_least_two',keep,87,1989),('other_85',other,85,1908)]
    pairs=list(combinations(methods,2))
    need(len(pairs) in (1,3) and pairs[0]==('rk4','discrete'),'stability pairs')
    need(all(hits[m].shape==(2017,3) and np.all((hits[m]==0)|(hits[m]==1)) for m in methods),'paired hits')
    ids=[dict(question_id=i,skill=k,skill_size=counts[k],in_87=int(u),in_85=int(v)) for i,k,u,v in zip(qids,labs,keep,other,strict=True)]
    rows=[];by_seed=[];profs=[]
    for j,(l,r) in enumerate(pairs):
        X=hits[l].astype(int);Y=hits[r].astype(int)
        base=[a for a in extra['skills-test.csv'] if (a['left'],a['right'])==(l,r) and a['n']>=2]
        need(len(base)==87 and {t['skill'] for t in base}==set(labs[keep]),'label coverage')
        for t in base:
            k=t['skill'];mask=labs==k
            ds=(X[mask]-Y[mask]).sum(0).tolist()
            need(t['n']==counts[k] and sum(ds)==t['net'] and [t['net_'+str(s)] for s in sk.SEEDS]==ds and sk.profile(ds)==t['profile'],'skill seed drift')
            profs.append({k:t[k] for k in ('left','right','skill','n','net_13','net_21','net_42','net','profile','gap_pp','holm_pair','holm_all')}|dict(in_85=int(k not in focal)))
        for scope,m,K,N in scopes:
            skills=[t for t in base if scope=='at_least_two' or t['skill'] not in focal]
            need(len(skills)==K and int(m.sum())==N==sum(t['n'] for t in skills),'stability support')
            d=X[m]-Y[m]
            head=dict(left=l,right=r,scope=scope,skills=K)
            rec=dict(**head,**sk.summary(X[m],Y[m]))
            seedrows=[]
            for col,s in enumerate(sk.SEEDS):
                a,b=(v[m,col] for v in (X,Y))
                net=int(a.sum()-b.sum())
                key='net_'+str(s)
                macro=lambda v:float(100*np.sum(v/size[m])/K)
                qa,qb=100*int(a.sum())/N,100*int(b.sum())/N
                ma,mb=macro(a),macro(b)
                z=dict(**head,seed=s,n=N,left_correct=int(a.sum()),right_correct=int(b.sum()),net=net,
                       left_pct=qa,right_pct=qb,gap_pp=100*net/N,macro_left_pct=ma,macro_right_pct=mb,macro_pp=macro(a-b),
                       higher=sum(t[key]>0 for t in skills),tied=sum(t[key]==0 for t in skills),lower=sum(t[key]<0 for t in skills))
                need(net==rec[key]==sum(t[key] for t in skills) and abs(z['macro_pp']-100*sum(t[key]/t['n'] for t in skills)/K)<1e-10,'seed differences')
                need(abs(ma-mb-z['macro_pp'])<1e-10 and abs(qa-qb-z['gap_pp'])<1e-10,'seed rates')
                seedrows.append(z)
            by_seed.extend(seedrows)
            for name in ('macro_left_pct','macro_right_pct','macro_pp'):
                rec[name]=float(np.mean([z[name] for z in seedrows]))
            rec.update(mean_higher=sum(t['net']>0 for t in skills),mean_tied=sum(t['net']==0 for t in skills),
                       mean_lower=sum(t['net']<0 for t in skills),perfect=sum(t['left_pct']==t['right_pct']==100 for t in skills),
                       **{k:sum(t['profile']==k for t in skills) for k in sk.PROFILES})
            need(sum(rec[k]for k in sk.PROFILES)==K and abs(rec['macro_pp']-np.mean([t['gap_pp'] for t in skills]))<1e-10,'macro coverage')
            for key,g in [('image',images),('linked',components)]:
                distinct,idx=np.unique(g[m],return_inverse=True)
                mat=np.zeros((len(distinct),2))
                np.add.at(mat[:,0],idx.reshape(-1),d.sum(1));np.add.at(mat[:,1],idx.reshape(-1),3)
                pt,lo,hi=map(float,boot(mat,lambda b:(100*b[...,0]/b[...,1])[...,None])[0])
                need(abs(rec['gap_pp']-pt)<1e-10 and np.isfinite([lo,hi]).all() and lo<=hi,'paired question interval')
                rec[key+'_groups']=len(distinct);rec[key+'_lo_pp']=lo;rec[key+'_hi_pp']=hi
            rec['linked_p']=float(sk.test(list(map(int,mat[:,0]))))
            rows.append(rec)
        a,b=rows[-2:]
        w=weights['summary'][j]
        need((w['left'],w['right'])==(l,r) and abs(a['macro_pp']-w['remaining_s_pp'])<1e-10,'renormalization')
        for col,s in enumerate(sk.SEEDS):
            key='net_'+str(s)
            need(a[key]-b[key]==int((X[chosen,col]-Y[chosen,col]).sum()) and a[key]+weights['bands'][4*j][key]==weights['bands'][4*j+3][key],'nested item counts')
    first,other=rows[:2]
    for rec,expected in zip((first,other),[(2,4,20,26,1771,1559),(-2,-2,6,2,1711,1507)]):
        need(tuple(rec[x] for x in ('net_13','net_21','net_42','net','image_groups','linked_groups'))==expected,'observed support')
    need([first[k]for k in (*sk.PROFILES,'mean_higher','mean_tied','mean_lower','perfect')]==[2,11,39,13,0,22,21,47,19,34],'profile counts')
    need({x['skill']for x in profs[:87]if x['profile']=='higher_all'}==set(focal),'original focal skills')
    need([round(r[k],3)for r in (first,other) for k in ('gap_pp','macro_pp','image_lo_pp','image_hi_pp','linked_lo_pp','linked_hi_pp','linked_p')]==[.436,-.076,-.284,1.171,-.36,1.23,.309,.035,-.316,-.685,.771,-.710,.761,.964],'reference estimates')
    if len(pairs)==3:
        for records,width in [(rows,2),(by_seed,6),(profs,87)]:
            for a,b,c in zip(records[:width],records[width:2*width],records[2*width:],strict=True):
                for k in ('scope','seed','n','skill','in_85'):
                    if k in a:need(a[k]==b[k]==c[k],'unaligned methods')
                for k in ('net','net_13','net_21','net_42','gap_pp','macro_pp'):
                    if k in a:need(abs(a[k]+c[k]-b[k])<1e-9,'nonadditive pair differences')
    return dict(summary=rows,seeds=by_seed),{'stability-summary.csv':rows,'stability-seeds.csv':by_seed,
            'stability-membership.csv':ids,'stability-skills.csv':profs}

