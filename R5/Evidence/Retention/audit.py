"""Recompute text perturbation outcomes from the six fits and anonymous question groups."""
from pathlib import Path as P
import json,hashlib,io,csv,gzip,sys,itertools
from collections import Counter,defaultdict
import numpy as np
assert __debug__ and sys.argv[1:] in ([],['--export'])
d=P(__file__).resolve().parent;e=d.parent
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(n,b):
 if sys.argv[1:]:(d/n).write_bytes(b)
 else:assert (d/n).read_bytes()==b,n
def save(n,a):
 f=io.StringIO(newline='');w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a);emit(n,f.getvalue().encode('utf-8-sig'))
m={r['question_id']:r for r in read(e/'Subgroups/membership.csv') if r['split']=='test'}
u={r['qid']:r for r in read(d/'stems.csv')};assert len(m)==2017 and u.keys()==m.keys()
S=(13,21,42);K=('irrelevant','paraphrase');M=('rk4','discrete')
ok={};locks={(x['method'],int(x['seed']),x['condition']):x for x in read(e/'Visual/sources.csv')}
for a,s,k in itertools.product(M,S,('nfe48',*K)):
 raw=gzip.decompress((e/('Seed42' if k=='nfe48' else 'Visual')/f'{a}-{s}-{k}.jsonl.gz').read_bytes())
 assert hashlib.sha256(raw).hexdigest()==locks[a,s,k]['sha256'] and locks[a,s,k]['weights']==locks[a,s,'nfe48']['weights']
 z=ok[a,s,k]={}
 for r in map(json.loads,raw.splitlines()):
  q=r['id'];assert q not in z and r['group']==m[q]['image_group'] and r['answer']==int(m[q]['gold']) and r['nfe']==48
  z[q]=int(r['prediction']==r['answer'])
 assert set(z)=={q for q in m if k!=K[1] or u[q]['rule']}
def pack(a):
 v=np.asarray(a);c,b,f,g=v.T
 return [len(a),int(c@(1-b)),int(f@(1-g)),int((1-c)@b),int((1-f)@g),int((b-c-g+f).sum()),int(c@f),int((c*f)@b),int((c*f)@g)]
def rec(k,l,s,a):
 return dict(condition=k,scope=l,seed=s,**dict(zip('trials rk4_lost discrete_lost rk4_gained discrete_gained net common rk4_kept discrete_kept'.split(),pack(a))))
records=[];per=[];strict=[];details=[];vectors=[];top={};metrics={}
for k in K:
 a={q:[[ok[j,s,t][q] for j in M for t in ('nfe48',k)] for s in S]for q in sorted(ok['rk4',13,k])}
 metrics[k]=a
 ty=defaultdict(list)
 for q,r in a.items():
  ty[m[q]['skill']].append(q)
  for s,t in zip(S,r):per.append(dict(condition=k,qid=q,seed=s,skill=m[q]['skill'],**dict(zip(('r_clean','r_changed','d_clean','d_changed'),t))))
 ranked=sorted(ty,key=lambda t:(-sum(pack(a[q])[5]for q in ty[t]),t))
 top[k]=ranked[:3]
 masks={'all':list(a),'omit_three':[q for q in a if m[q]['skill'] not in ranked[:3]]}
 for b in '01':masks['stem_seen_'+b]=[q for q in a if m[q]['known_stem']==b]
 for sk in ranked:masks['skill/'+sk]=ty[sk]
 for t in sorted(set(u[q]['rule'] for q in a)):masks['rule/'+(t or 'ineligible')]=[q for q in a if u[q]['rule']==t]
 for l,qs in masks.items():
  for j,s in enumerate((*S,'all')):records.append(rec(k,l,s,[r for q in qs for i,r in enumerate(a[q]) if i==j or j==3]))
  if l in ('all','omit_three'):
   vectors.append((k,l,'change',{q:(pack(a[q])[5],3)for q in qs}))
   vectors.append((k,l,'retention',{q:(pack(a[q])[7]-pack(a[q])[8],pack(a[q])[6])for q in qs}))
for label,keys in [('added',K[:1]),('rewrite',K[1:]),('both',K)]:
 a={}
 for q in sorted(metrics[K[1]]):
  vals=[r for k in keys for r in metrics[k][q]]
  if all(r[0]*r[2] for r in vals):
   a[q]=tuple(int(all(row[i]for row in vals))for i in (1,3))
   details.append(dict(condition=label,qid=q,skill=m[q]['skill'],rk4=a[q][0],discrete=a[q][1]))
 for scope in ['all','omit_three',*sorted({m[q]['skill'] for q in metrics[K[1]]})]:
  sel={q:t for q,t in a.items()if scope=='all' or scope=='omit_three' and m[q]['skill']not in top[K[1]] or m[q]['skill']==scope}
  c=Counter(sel.values())
  strict.append(dict(condition=label,scope=scope,n=len(sel),rk4=c[1,1]+c[1,0],discrete=c[1,1]+c[0,1],rk4_only=c[1,0],discrete_only=c[0,1],net=c[1,0]-c[0,1]))
  if scope in ('all','omit_three'):vectors.append((label,scope,'strict',{q:(x-y,1)for q,(x,y)in sel.items()}))
def boot(stem):
 parent={q:q for q in m}
 def root(q):
  while parent[q]!=q:q=parent[q]
  return q
 for field in ('stem' if stem else 'template_id','image_group'):
  seen={}
  for q in sorted(m):
   tag=(u if field=='stem'else m)[q][field]
   i,j=sorted((root(q),root(seen.setdefault(tag,q))));parent[j]=i
 labels,ix=np.unique([root(q)for q in sorted(m)],return_inverse=True);h=len(labels);assert h==(568 if stem else 1587)
 mat=np.zeros((h,len(vectors)*2))
 for q,g in zip(sorted(m),ix):
  for j,(_,_,_,a)in enumerate(vectors):mat[g,2*j:2*j+2]+=a.get(q,(0,0))
 rng=np.random.default_rng(728);samples=[]
 for i in range(100):
  w=np.array([np.bincount(r,minlength=h) for r in rng.integers(0,h,(100,h))])
  z=w@mat;assert (z[:,1::2]>0).all();samples.append(100*z[:,::2]/z[:,1::2])
 out=[]
 for j,(k,l,name,_) in enumerate(vectors):
  num,n=mat[:,j*2:j*2+2].sum(0)
  vals=np.percentile(np.concatenate(samples)[:,j],[.5,2.5,97.5,99.5])
  out.append(dict(group='stem'if stem else 'template',condition=k,scope=l,metric=name,groups=int(np.count_nonzero(mat[:,2*j+1])),net=int(num),n=int(n),pp=round(100*num/n,6),**dict(zip(['low99','low','high','high99'],[round(float(v),6) for v in vals]))))
 return out
ci=boot(False)+boot(True)
focus=[r for r in records if r['scope']=='all'];assert [r['net']for r in focus]==[2,31,31,64,0,20,11,31]
assert len(per)==8841 and len(details)==2349
save('comparisons.csv',records);save('decisions.csv',per);save('strict.csv',strict);save('strict-items.csv',details);save('intervals.csv',ci)
out=dict(top=top,counts=focus,ci=ci,strict=[r for r in strict if r['scope'] in ('all','omit_three') or r['scope']in top[K[1]]],skills=[r for r in records if r['scope'][6:]in top[r['condition']] or r['scope']in ('omit_three','stem_seen_1','stem_seen_0')])
data=json.dumps(out,sort_keys=True,ensure_ascii=False,indent=1).encode();emit('summary.json',data)
print('Verified 8841 paired outcomes, 783 shared successes, both grouping schemes',hashlib.sha256(data).hexdigest())
