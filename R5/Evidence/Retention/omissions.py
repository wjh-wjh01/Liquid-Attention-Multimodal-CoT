"""Replicate Table S14o O8a and O8b from de-identified split membership and O7 decisions."""
from pathlib import Path as P
import csv,json,sys,collections,io,hashlib,itertools
import numpy as np
assert __debug__ and sys.argv[1:] in ([],['--export'])
d=P(__file__).resolve().parent;e=d.parent
def rd(f):
 with f.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def emit(k,raw):
 if sys.argv[1:]:(d/k).write_bytes(raw)
 else:assert (d/k).read_bytes()==raw,k
def save(name,rows):
 f=io.StringIO(newline='');w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 emit(name,f.getvalue().encode('utf-8-sig'))
def canon(t):return json.dumps(t,sort_keys=True,ensure_ascii=False,indent=1,allow_nan=False).encode()
assert hashlib.sha256((d/'decisions.csv').read_bytes()).hexdigest()=='6f831a21a00e543432738f1e1f30bed7e217905ea722de7e2d9c26ebc178985d'
m={x['question_id']:x for x in rd(e/'Subgroups/membership.csv')if x['split']=='test'}
st={x['qid']:x for x in rd(d/'stems.csv')}
z={(x['split'],x['question_id']):x for x in rd(e/'Training/splits.csv')if x['split'] in ('train','test')}
rows=rd(d/'template-keys.csv')
key={(r['split'],r['qid']):r for r in rows}
assert set(key)==set(z) and len(key)==len(rows)==6743 and set(st)==set(m)
def count(tag):return collections.Counter(v[tag]for (split,q),v in key.items() if split=='train')
full,loose,stem=map(count,('ordered','unordered','stem'))
assert not {v['image_group']for (s,q),v in z.items() if s=='train'}&{v['image_group']for v in m.values()}
for a,b in [('ordered','unordered'),('unordered','stem')]:
 pairs={}
 for v in key.values():assert pairs.setdefault(v[a],v[b])==v[b]
for q,v in m.items():
 row=key['test',q]
 assert z['test',q]['image_group']==v['image_group'] and z['test',q]['template_id']==v['template_id']
 assert int(v['train_count'])==full[row['ordered']] and int(st[q]['training_count'])==stem[row['stem']]
 assert full[row['ordered']]<=loose[row['unordered']]
seeds=(13,21,42);conditions=('irrelevant','paraphrase')
Q=sorted(q for q in m if st[q]['rule'])
raw=rd(d/'decisions.csv')
D={(x['qid'],int(x['seed']),x['condition']):tuple(int(x[k])for k in ('r_clean','r_changed','d_clean','d_changed'))for x in raw}
assert len(D)==len(raw)==8841 and len(Q)==930
def skill(q):return m[q]['skill']
def test(q,which,ss,orig):
 return int(all(D[q,s,k][which] and (not orig or D[q,s,k][which-1])for s in ss for k in conditions))
def passes(q,ss=seeds,orig=False):return test(q,1,ss,orig),test(q,3,ss,orig)
def net(q,ss=seeds,orig=False):
 a,b=passes(q,ss,orig);return a-b
B=[q for q in Q if all(D[q,s,k][0] and D[q,s,k][2]for s in seeds for k in conditions)]
maps=json.loads((d/'summary.json').read_bytes())['top']['paraphrase']
assert maps==['Identify the Thirteen Colonies','Oceans and continents','Identify oceans and continents']
H=[q for q in B if skill(q)in maps];R=[q for q in B if skill(q)not in maps]
assert (len(B),len(H),len(R))==(783,159,624)
joint={x['qid']:(int(x['rk4']),int(x['discrete']))for x in rd(d/'strict-items.csv')if x['condition']=='both'}
assert joint=={q:passes(q) for q in B}
def summary(label,ids,ss=seeds,orig=False):
 n=len(ids);x=sum(test(q,1,ss,orig)for q in ids);y=sum(test(q,3,ss,orig)for q in ids)
 return dict(scope=label,n=n,rk4=x if n else None,discrete=y if n else None,net=x-y if n else None,pp=round(100*(x-y)/n,6) if n else None)
def fixed(name,ids):
 t=summary(name,ids)
 for s in seeds:t['seed_'+str(s)]=sum(net(q,[s])for q in ids)if ids else None
 return t
types=sorted(set(skill(q)for q in Q));assert len(types)==33
skills=[fixed(k,[q for q in B if skill(q)==k]) for k in types]
eligible=[t['scope']for t in skills if t['n']]
omis=[summary(k,[q for q in B if skill(q)!=k]) for k in eligible]
other=[t for t in skills if t['n']and t['scope']not in maps]
signs=[sum((int(t['net']>0)-int(t['net']<0))==s for t in other) for s in [1,0,-1]]
assert len(eligible)==28 and signs==[8,14,3] and not any(all(t['seed_'+str(s)]>0 for s in seeds)for t in other)
save('retention-by-skill.csv',skills);save('leave-one-skill.csv',omis)
strata=[('all',B),('map',H),('remaining',R)]
for name,freq,tag in [('ordered',full,'ordered'),('unordered',loose,'unordered')]:
 for match in (True,False):
  strata.append((name+('_seen' if match else '_unseen'),[q for q in H if bool(freq[key['test',q][tag]])==match]))
for known in (True,False):strata.append(('stem_'+('seen' if known else 'unseen'),[q for q in B if bool(int(st[q]['training_count']))==known]))
templates=[]
for label,ids in strata:
 t=fixed(label,ids)
 t.update(stems=len({st[q]['stem']for q in ids}),images=len({m[q]['image_group']for q in ids}),colonies=sum(skill(q)==maps[0] for q in ids))
 templates.append(t)
save('retention-by-template.csv',templates)
# All of the original test questions determine the connected components, before any restriction.
parent={q:q for q in m}
def root(q):
 while parent[q]!=q:q=parent[q]
 return q
for f in (lambda q:st[q]['stem'],lambda q:m[q]['image_group']):
 lookup={}
 for q in sorted(m):
  a,b=sorted((root(q),root(lookup.setdefault(f(q),q))));parent[b]=a
groups=sorted({root(q)for q in m});assert len(groups)==568
idx={q:groups.index(root(q))for q in m}
spec=[('all',B,seeds,False),('remaining',R,seeds,False),('all_with_original',Q,seeds,True),('remaining_with_original',[q for q in Q if skill(q)not in maps],seeds,True)]
for name,ids in [('all',B),('remaining',R)]:
 for s in seeds:spec.append((name+'_omit_'+str(s),ids,tuple(i for i in seeds if i!=s),False))
mat=np.zeros((568,2*len(spec)))
for j,(_,ids,ss,orig)in enumerate(spec):
 for q in ids:mat[idx[q],2*j:2*j+2]+=(net(q,ss,orig),1)
rng=np.random.default_rng(728);draws=[]
for i in range(100):
 z=np.array([np.bincount(x,minlength=568)for x in rng.integers(0,568,(100,568))])@mat
 assert (z[:,1::2]>0).all()
 draws.append(100*z[:,::2]/z[:,1::2])
intervals=[]
for j,(label,ids,ss,orig) in enumerate(spec):
 t=summary(label,ids,ss,orig)
 lo,hi=np.percentile(np.concatenate(draws)[:,j],[2.5,97.5])
 t.update(groups=int(np.count_nonzero(mat[:,j*2+1])),low=round(float(lo),6),high=round(float(hi),6))
 intervals.append(t)
save('retention-intervals.csv',intervals)
out=dict(by_template=templates,checks=intervals,skills=eligible,signs=signs,omit_min=min(omis,key=lambda x:x['pp']),omit_max=max(omis,key=lambda x:x['pp']))
emit('sensitivity.json',canon(out))
print('Verified O8a and O8b. 28 single-skill omissions, fixed-sample seed omissions, training templates and 10000 paired draws.',hashlib.sha256(canon(out)).hexdigest())
