"""Full-test weighting diagnostics. Compute all terms from the same paired predictions."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations

def run(panel,methods,sk,sizes,extra):
    items,_,v,_=panel
    need=sk.need
    seeds=sk.SEEDS
    labels=defaultdict(list)
    for i,item in enumerate(items):
        labels[item['skill']].append(i)
    N,K,J=len(items),len(labels),len(seeds)
    need((N,K,J)==(2017,115,3) and len({r['question_id'] for r in items})==N,'weighting denominators')
    need(all(v[m].shape==(N,J) and ((v[m]==0)|(v[m]==1)).all() for m in methods),'paired outcomes')
    pairs=list(combinations(methods,2))
    grid={(x['left'],x['right']):x for x in sizes['grid'] if x['min_questions']==1}
    source={(x['left'],x['right'],x['skill']):x for x in extra['skills-test.csv']}
    need(list(grid)==pairs and len(source)==K*len(pairs),'weighting contrasts')
    detail=[];single=[];bands=[];summary=[]
    def part(n):return '1' if n==1 else '2 to 9' if n<10 else '10 or more'
    def clean(d):return {k:float(x) if isinstance(x,F) else x for k,x in d.items()}
    for left,right in pairs:
        both=dict(left=left,right=right)
        group=[];ones=[]
        for name,ids in sorted(labels.items()):
            ids=sorted(ids,key=lambda i:int(items[i]['question_id']))
            n=len(ids);orig=source[left,right,name]
            hits=[[int(v[m][ids,j].sum()) for j in range(J)] for m in (left,right)]
            ds=[a-b for a,b in zip(*hits)]
            need(n==orig['n'] and ds==[orig['net_'+str(s)] for s in seeds],'paired cell '+name)
            net=sum(ds)
            q=F(100*net,J*N);s=F(100*net,J*K*n)
            row=dict(**both,skill=name,n=n,band=part(n),question_ids=' '.join(items[i]['question_id'] for i in ids),
                     left_correct=sum(hits[0]),right_correct=sum(hits[1]),net=net,
                     **{f'net_{seed}':d for seed,d in zip(seeds,ds)},skill_gap_pp=s*K,
                     q_weight_pct=F(100*n,N),s_weight_pct=F(100,K),q_contribution_pp=q,s_contribution_pp=s,change_pp=s-q)
            group.append(row);detail.append(clean(row))
            if n==1:
                single_row=dict(**both,question_id=row['question_ids'],skill=name,
                    **{f'{side}_{seed}':a for side,h in zip(('left','right'),hits) for seed,a in zip(seeds,h)},
                    **{f'net_{seed}':d for seed,d in zip(seeds,ds)},net=net,q_contribution_pp=q,s_contribution_pp=s,change_pp=s-q)
                ones.append(single_row)
        ones.sort(key=lambda r:int(r['question_id']))
        single.extend(map(clean,ones))
        cuts=[]
        for band in ('1','2 to 9','10 or more','All'):
            cells=[r for r in group if band=='All' or r['band']==band]
            entry=dict(**both,band=band,skills=len(cells),n=sum(r['n'] for r in cells),
                       higher=sum(r['net']>0 for r in cells),tied=sum(r['net']==0 for r in cells),lower=sum(r['net']<0 for r in cells))
            for f in ['net',*[f'net_{seed}' for seed in seeds],'q_weight_pct','s_weight_pct','q_contribution_pp','s_contribution_pp','change_pp']:
                entry[f]=sum(r[f] for r in cells)
            cuts.append(entry);bands.append(clean(entry))
        first,*_,total=cuts
        need([(r['skills'],r['n'])for r in cuts]==[(28,28),(41,199),(46,1790),(115,2017)],'size bands')
        for k in total.keys()-{'left','right','band'}:need(sum(r[k]for r in cuts[:-1])==total[k],'partition '+k)
        need(len(ones)==28 and total['s_weight_pct']==total['q_weight_pct']==100,'weights or singleton count')
        g=grid[left,right]
        q,s=total['q_contribution_pp'],total['s_contribution_pp']
        need(abs(float(q)-g['gap_pp'])<1e-10 and abs(float(s)-g['macro_pp'])<1e-10,'full weighting mismatch')
        rec=dict(**both,q_pp=q,s_pp=s,change_pp=s-q,singleton_change_pp=first['change_pp'],
                 remaining_s_pp=(s-first['s_contribution_pp'])*K/(K-28),
                 singleton_higher=first['higher'],singleton_tied=first['tied'],singleton_lower=first['lower'])
        for seed in seeds:
            key=f'net_{seed}'
            rec[f'q_{seed}_pp']=F(100*total[key],N)
            rec[f's_{seed}_pp']=sum(F(100*r[key],K*r['n']) for r in group)
            for label,field in [('q','gap'),('s','macro')]:
                need(abs(float(rec[f'{label}_{seed}_pp'])-g[f'{field}_{seed}_pp'])<1e-10,'seed reconciliation')
        summary.append(clean(rec))
        if (left,right)==('rk4','discrete'):
            need([(r['question_id'],r['net'])for r in ones if r['net']]==[('576',-2),('1950',1),('7349',-2),('12924',-2),('18294',-1)],'singleton IDs')
            need([r['net'] for r in cuts]==[-6,-1,27,20] and [first[k]for k in ('higher','tied','lower')]==[1,23,4],'singleton counts')
            need([round(float(x),2)for x in (q,s,first['q_contribution_pp'],first['s_contribution_pp'],first['change_pp'],rec['remaining_s_pp'])]==[.33,-1.80,-.10,-1.74,-1.64,-.08],'published rounding')
            need(round(float(first['change_pp']/(s-q))*100,1)==77.1,'shift share')
            need([round(float(rec[f's_{seed}_pp']),2)for seed in seeds]==[-3.18,-2.09,-.13],'full skill gaps by seed')
    if len(pairs)==3:
        for data,length in [(detail,115),(bands,4),(single,28),(summary,1)]:
            for a,b,c in zip(data[:length],data[length:2*length],data[2*length:],strict=True):
                for f in a:
                    if f.startswith('net') or f.endswith('_pp'):
                        need(abs(a[f]+c[f]-b[f])<1e-9,'three-way reconciliation '+f)
    return dict(bands=bands,summary=summary),{'weight-skills.csv':detail,'weight-singletons.csv':single,
           'weight-bands.csv':bands,'weight-summary.csv':summary}
