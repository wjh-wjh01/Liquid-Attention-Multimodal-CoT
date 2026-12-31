"""Exploratory analysis of archived ScienceQA predictions. Run only against the matching release."""
from collections import defaultdict
from pathlib import Path
import csv, hashlib, json, gzip, itertools, math
import numpy as np
assert __debug__
import io,sys
D=Path(__file__).resolve().parent
E=D.parent
assert sys.argv[1:] in ([],['--export'])
export=bool(sys.argv[1:])
def emit(name,b):
 p=D/name
 if export:p.write_bytes(b)
 else:assert p.read_bytes()==b,name
def write(name,a):
 f=io.StringIO(newline='')
 w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a)
 emit(name+'.csv',f.getvalue().encode('utf-8-sig'))
S=(13,21,42)
R,L='rk4','discrete'
M=(R,L)
MAG='Compare magnitudes of magnetic forces'
CAR='Identify and select countries of the Caribbean'
sha=lambda b:hashlib.sha256(b).hexdigest()
raw=lambda x:json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def read(f):
 with f.open(encoding='utf-8-sig',newline='') as indata:return list(csv.DictReader(indata))
def load(f):return json.loads(f.read_bytes())
meta={x['question_id']:x for x in read(E/'Subgroups/membership.csv') if x['split']=='test'}
templ={q:v['template_id'] for q,v in meta.items()}

test={q:dict(group=r['image_group'],choices=range(int(r['options'])))for q,r in meta.items()}
gold={q:int(x['gold'])for q,x in meta.items()}
assert len(test)==2017
groups=defaultdict(list)
for q,x in test.items():groups[templ[q]].append(q)
diff={t:z for t,z in groups.items() if len({gold[q]for q in z})>1 and len({test[q]['group']for q in z})>1}
assert len(diff)==57 and all(len(z)==len({test[q]['group'] for q in z}) for z in diff.values())
mag={q for q in test if meta[q]['skill']==MAG}
pairs={int(r['pair']):(r['a'],r['b']) for r in read(E/'Training/switch-design.csv')}
paired={q for qs in pairs.values() for q in qs}
assert len(pairs)==93 and len(paired)==186 and all(templ[q]==templ[t] and gold[q]!=gold[t] and test[q]['group']!=test[t]['group'] and meta[q]['static_pair']==str(j)==meta[t]['static_pair'] for j,(q,t) in pairs.items())
assert set(diff)=={templ[q] for q in paired}
mp={j:v for j,v in pairs.items() if set(v)<=mag}
mq=mag&paired
assert (len(mag),len(mp),len(mq),len({templ[q]for q in mq}))==(78,21,42,17)
assert len({test[q]['group'] for q in mag})==78
fits={(x['method'],int(x['seed'])):(int(x['selected_update']),x['weights_sha256'])for x in read(E/'training-work.csv') if x['method'] in M}
assert len(fits)==6
ref={x['name']:x for x in load(E/'Seed42/sources.json')}

extra=load(D/'additional.json')
assert len(ref)==12 and len(extra)==30
ref.update({r['name']:r for r in extra})
assert len(ref)==42
conditions=('nfe48','rotate','noise','occlude','irrelevant','paraphrase')
pred={};sw={};src=[]
def top(x):
 v=x['choice_log_likelihoods'];assert all(map(math.isfinite,v)) and v.index(max(v))==x['prediction']
 return x['prediction']
for m,s in itertools.product(M,S):
 for k in (*conditions,'switch'):

  fn=f'{m}-{s}-{k}.jsonl.gz'
  dn=ref[fn];h=dn['meta']
  b=gzip.decompress(((E/'Seed42' if k in ('nfe48','rotate') else D)/fn).read_bytes())
  assert dn['sha256']==sha(b) and dn['device']=='RTX 4090'
  assert h==dict(method=m,seed=s,selected=fits[m,s][0],weights=fits[m,s][1],condition=k,frozen='d1da38b41be833518a17a52b138f47d951066eeb4e78dcd11f60226253ac15b2')
  assert all(dn[key]==ref['rk4-13-nfe48.jsonl.gz'][key]for key in ('protocol','adapter'))
  n=186 if k=='switch' else 930 if k=='paraphrase' else 2017
  assert len(b.splitlines())==n
  src.append(dict(method=m,seed=s,condition=k,items=n,step=h['selected'],weights=h['weights'],sha256=sha(b)))
  a={};token=sha(raw(h))
  for i,line in enumerate(b.splitlines()):
   x=json.loads(line);sig=x.pop('sha256')
   assert sig==sha(raw(x)) and x['token']==token and x['index']==i
   q=x['id'];assert q not in a
   if k!='switch':
    perm=list(range(len(test[q]['choices'])))
    if k=='rotate':perm=perm[1:]+perm[:1]
    assert x['group']==test[q]['group'] and x['answer']==gold[q] and x['nfe']==48 and x['steps']==(12 if m==R else 48)
    assert perm==x['new_to_original'] and perm[x['raw_prediction']]==top(x) and x['correct']==(gold[q]==x['prediction'])
    a[q]=top(x)
   else:
    t=x['to'];j=x['pair'];a[q]=t
    assert {q,t}==set(pairs[j]) and (x['answer_A'],x['answer_B'])==(gold[q],gold[t])
    assert [(u['cut'],u['mode'])for u in x['traces']]==[(24,'carry'),(24,'reset'),(24,'instant'),(12,'carry'),(36,'carry')]
    for u in x['traces']:
     c,l=u['cut'],u['mode'];sid=m,s,q,c,l
     assert u['nfe']==48 and u['initial']['nfe']==c and [w['nfe']for w in u['after']]==list(range(c+4,49,4))
     y=top(u['initial']);after=list(map(top,u['after']));z=after[-1]
     sw[sid]=(t,y,z,x['template'])
  assert len(a)==n and set(a)<=set(test)
  if k!='paraphrase':assert set(a)==(paired if k=='switch' else set(test))
  if k!='switch':pred[m,s,k]=a
assert len(sw)==5580
assert len({(templ[q],u[3]) for (_,_,q,_,_),u in sw.items()})==len({u[3] for u in sw.values()})==57
assert all(int(meta[q]['train_count'])>0 for q in mag)
assert len({q for q in mag if templ[q] in diff})==53

assert [{k:str(v) for k,v in r.items()} for r in src]==read(D/'sources.csv')
for r in read(E/'Seed42/rotation_pairs.csv'):
 if r['split']!='test':continue
 m,s,q=r['method'],int(r['seed']),r['question_id']
 assert [pred[m,s,k][q]+1 for k in ('nfe48','rotate')]==[int(r['original_slot']),int(r['mapped'])]
for m,s in itertools.product(M,S):pred[m,s,'formal']={}
for r in read(E/'answers.csv'):
 m,s,q=r['method'],int(r['seed']),r['question_id']
 if m not in M:continue
 assert int(r['answer'])==gold[q] and int(r['selected_step'])==fits[m,s][0]
 pred[m,s,'formal'][q]=int(r['prediction'])
def ok(m,s,k,q):return int(pred[m,s,k][q]==gold[q])
def both(m,s,k,p):return int(all(ok(m,s,k,q) for q in p))
for r in read(E/'Seed42/rotation_magnetic_pairs.csv'):
 j,s=int(r['pair']),int(r['seed']);k='rotate' if r['order']=='rotation' else 'nfe48'
 assert all(both(m,s,k,mp[j])==int(r[m+'_both'])for m in M)
print('Verified 42 source journals, 6 selected fits, R5 tables and all 5580 switch traces')
def compare(scope,outcome,data):
 # One row per event, with all repeated measurements for a template retained together.
 stats=defaultdict(lambda:[0,0]);a=b=n=rl=lr=0
 for t,x,y in data:
  stats[t][0]+=int(x)-int(y);stats[t][1]+=1;a+=int(x);b+=int(y);n+=1;rl+=int(x and not y);lr+=int(y and not x)
 g=len(stats);mat=np.array([stats[i]for i in sorted(stats)],dtype=np.int64)
 rng=np.random.default_rng(728)
 r=mat[rng.integers(0,g,(10000,g))].sum(1)
 lo,hi=np.quantile(100*r[:,0]/r[:,1],[.025,.975])
 return dict(scope=scope,outcome=outcome,templates=g,n=n,rk4=a,discrete=b,rk4_only=rl,discrete_only=lr,gap_pp=100*(a-b)/n,low=lo,high=hi)
def joint(m,s,p):return int(all(both(m,s,k,p)for k in ('nfe48','rotate')))
def strict(m,p):return int(all(joint(m,s,p)for s in S))
out=[];conditions_by_seed=[];expanded=[];groups_by_seed=[]
for scope,subset in [('magnetic',mp),('remaining',{j:p for j,p in pairs.items()if j not in mp}),('all',pairs)]:
 for k in ('formal',*conditions,'both_orders'):
  valid={j:p for j,p in subset.items()if k=='both_orders' or all(set(p)<=pred[m,s,k].keys()for s in S for m in M)}
  def pair_success(m,s,p):return joint(m,s,p)if k=='both_orders' else both(m,s,k,p)
  for s in S:
   counts=[sum(pair_success(m,s,p)for p in valid.values()) for m in M]
   conditions_by_seed.append(dict(scope=scope,condition=k,seed=s,pairs=len(valid),rk4=counts[0]if valid else None,discrete=counts[1]if valid else None))
  if valid:out.append(compare(scope,k,[(templ[p[0]],*[pair_success(m,s,p)for m in M])for p in valid.values()for s in S]))
 out.append(compare(scope,'all_fits_and_orders',[(templ[p[0]],*[strict(m,p)for m in M])for p in subset.values()]))
 zz={t:z for t,z in diff.items()if scope=='all' or (z[0]in mag)==(scope=='magnetic')}
 assert all(len({q in mag for q in z})==1 for z in zz.values())
 xx=[q for z in zz.values()for q in z]
 for t,z in zz.items():
  if scope!='all':
   for q in z:expanded.append(dict(scope=scope,template=t,id=q,pair=meta[q]['static_pair'],**{f'{m}_{s}_{k}':ok(m,s,k,q)for m in M for s in S for k in ('nfe48','rotate')},**{m+'_all':strict(m,[q])for m in M}))
 out.append(compare(scope,'all_items_in_eligible_templates_per_item',[(templ[q],*[strict(m,[q])for m in M])for q in xx]))
 out.append(compare(scope,'all_items_in_eligible_templates_per_template',[(t,*[strict(m,z)for m in M])for t,z in zz.items()]))
 for s in S:
  groups_by_seed.append(dict(scope=scope,items=len(xx),seed=s,**{m+'_'+k:sum(ok(m,s,k,q) for q in xx)for m in M for k in ('nfe48','rotate')},**{m+'_both':sum(joint(m,s,[q]) for q in xx) for m in M}))
 eligible=[(q,t)for z in zz.values() for q,t in itertools.combinations(z,2) if gold[q]!=gold[t] and test[q]['group']!=test[t]['group']]
 for k in ('nfe48','rotate'):
  out.append(compare(scope,'overlapping_pairs_'+k,[(templ[p[0]],*[both(m,s,k,p)for m in M])for p in eligible for s in S]))
 for cut,mode in [(12,'carry'),(24,'carry'),(36,'carry'),(24,'instant'),(24,'reset')]:
  a=[]
  for j,p in subset.items():
   for q in p:
    for s in S:
     u,v=[sw[m,s,q,cut,mode]for m in M];t=u[0];assert t==v[0] and u[3]==v[3]
     a.append((u[3],u[2]==gold[t],v[2]==gold[t],u[1]==v[1]==gold[q],all(both(m,s,'nfe48',p)for m in M),s))
  for cond,i in [('all',None),('commonA',3),('commonStatic',4)]:
   if i and (cut,mode)!=(24,'carry'):continue
   keep=[row for row in a if not i or row[i]]
   r=compare(scope,f'switch_{cut}_{mode}_{cond}',[v[:3] for v in keep])
   out.append(r)
   for s in S:
    g=[v for v in keep if v[-1]==s]
    conditions_by_seed.append(dict(scope=scope,condition=r['outcome'],seed=s,pairs=len(g),rk4=sum(x[1]for x in g),discrete=sum(x[2]for x in g)))

write('pair_intervals',out)
write('by_seed',conditions_by_seed)
write('eligible_items',expanded)
write('eligible_by_seed',groups_by_seed)
errors=[];switch_rows=[]
for j,p in mp.items():
 for s in S:
  for q in p:
   t=next(u for u in p if q!=u)
   if not ok(L,s,'rotate',q):
    errors.append(dict(pair=j,seed=s,question_id=q,partner=t,template=templ[q],gold=gold[q],original=pred[L,s,'nfe48'][q],rotation=pred[L,s,'rotate'][q],partner_rotation=pred[L,s,'rotate'][t],same=int(pred[L,s,'rotate'][q]==pred[L,s,'rotate'][t]),original_error=1-ok(L,s,'nfe48',q)))
   switch_rows.append(dict(pair=j,seed=s,source=q,target=t,**{m+'_static_B':ok(m,s,'nfe48',t) for m in M},**{m+'_final_B':int(sw[m,s,q,24,'carry'][2]==gold[t]) for m in M},common_static=int(all(both(m,s,'nfe48',p) for m in M))))
assert len(errors)==8 and len({r['question_id']for r in errors})==7 and len({r['template'] for r in errors})==6
assert sum(r['same'] for r in errors)==sum(r['original_error'] for r in errors)==6
assert {r['question_id'] for r in errors if not r['original_error']}=={'16535','5956'}
assert len(switch_rows)==126
assert sum(x['rk4_final_B'] and not x['discrete_final_B'] and not x['discrete_static_B'] for x in switch_rows)==6

write('rotation_errors',errors)
write('directions',switch_rows)
gaps=[]
for k in conditions[1:]:
 valid=set(pred[R,13,k]);assert all(set(pred[m,s,k])==valid for m in M for s in S)
 for name,sub in [('all',valid),('without_magnet',valid-mag),('without_both',{q for q in valid if q not in mag and meta[q]['skill']!=CAR})]:
  vals=[[sum(ok(m,s,k,q)-ok(m,s,'nfe48',q)for q in sub) for s in S]for m in M]
  gains=[a-b for a,b in zip(*vals)]
  delta=100*sum(gains)/(3*len(sub))
  gaps.append(dict(condition=k,scope=name,n=len(sub),rk4_delta_pp=100*sum(vals[0])/(3*len(sub)),discrete_delta_pp=100*sum(vals[1])/(3*len(sub)),gap_pp=delta,net13=gains[0],net21=gains[1],net42=gains[2]))
# Report 99% marginal bootstrap intervals as a five-perturbation sensitivity check.
def image_ci(sub,k):
 ids=sorted(sub,key=int)
 groups,j=np.unique([meta[q]['image_group']for q in ids],return_inverse=True)
 a=np.array([sum(ok(R,s,k,q)-ok(L,s,k,q)-ok(R,s,'nfe48',q)+ok(L,s,'nfe48',q)for s in S)/3 for q in ids])
 h=len(groups);den=np.bincount(j);num=np.bincount(j,weights=a)
 rng=np.random.default_rng(728)
 y=[]
 for i in range(0,10000,128):
  ix=rng.integers(0,h,(min(128,10000-i),h))
  y.extend(num[ix].sum(1)/den[ix].sum(1)*100)
 return np.quantile(y,[.005,.025,.975,.995])
for a in gaps:
 k=a['condition']
 sub={q for q in pred[R,13,k] if a['scope']=='all' or (q not in mag and (a['scope']=='without_magnet' or meta[q]['skill']!=CAR))}
 ll,l,u,uu=image_ci(sub,k)
 a.update(low=l,high=u,low99=ll,high99=uu)
# Sensitivity to dependencies from shared stimuli and ordered templates across the test set.
parent={q:q for q in test}
def root(q):
 while parent[q]!=q:q=parent[q]
 return q
for k in ('template_id','image_group'):
 seen={}
 for q in sorted(test):
  u,v=sorted((root(q),root(seen.setdefault(meta[q][k],q))))
  parent[v]=u
assert len({root(q)for q in test})==1587
links=[]
for a in gaps:
 k=a['condition'];sub={q for q in pred[R,13,k] if a['scope']=='all' or (q not in mag and (a['scope']!='without_both' or meta[q]['skill']!=CAR))}
 groups,ix=np.unique([root(q) for q in sorted(test)],return_inverse=True)
 mat=np.zeros((len(groups),2),int)
 for q,g in zip(sorted(test),ix):
  if q in sub:mat[g]+=np.array([sum(ok(R,s,k,q)-ok(L,s,k,q)-ok(R,s,'nfe48',q)+ok(L,s,'nfe48',q) for s in S),3])
 rng=np.random.default_rng(728);draws=[]
 for i in range(100):
  z=mat[rng.integers(0,len(groups),size=(100,len(groups)))].sum(1)
  draws.extend(100*z[:,0]/z[:,1])
 lo99,lo,hi,hi99=np.percentile(draws,[.5,2.5,97.5,99.5])
 assert abs(100*mat[:,0].sum()/mat[:,1].sum()-a['gap_pp'])<1e-8
 links.append(dict(condition=k,scope=a['scope'],n=len(sub),contributing_components=int((mat[:,1]>0).sum()),gap_pp=a['gap_pp'],low=lo,high=hi,low99=lo99,high99=hi99))

write('perturbations',gaps)
write('linked',links)
fixed=dict(pairs=out,by_seed=conditions_by_seed,changes=gaps,linked=links)
control={}
allmag=[q for z in diff.values() for q in z if q in mag]
assert len(allmag)==53
def report(native):
 assert len(native)==6051 and set(native)==set(itertools.product(S,meta))
 return [sum(all(native[s,q] for s in S for q in p) for p in mp.values()),sum(all(native[s,q] for s in S)for q in allmag)]
for method in (*M,'mcout_multi'):
 rows=[x for x in read(E/'answers.csv')if x['method']==method]
 if rows:
  assert len(rows)==6051 and all(int(x['answer'])==gold[x['question_id']] for x in rows)
  control[method]=report({(int(x['seed']),x['question_id']):int(x['prediction'])==gold[x['question_id']] for x in rows})
if (E/'Instant').is_dir():
 native={}
 with gzip.open(E/'Instant/scores.jsonl.gz','rt')as f:
  for s,q,g,y,p,*rest in map(json.loads,f):
   assert g==test[q]['group'] and y==gold[q] and (s,q)not in native
   native[s,q]=p==y
 control['instant']=report(native)
reversal=None
if (E/'Seed42/receipt.json').exists():
 z=[r for r in read(E/'Seed42/reversal_pairs.csv') if r['split']=='test']
 assert len(z)==12102
 reversal={}
 for m in M:
  native={(int(r['seed']),r['question_id']):int(r['before']) and int(r['after']) for r in z if r['method']==m}
  reversal[m]=report(native)
summary=dict(fixed=fixed,controls=control,reversal=reversal,digest=sha(json.dumps(fixed,sort_keys=True).encode()))
emit('summary.json',raw(summary))
print('Verified all 42 journals and 5,580 traces. Template and image resampling matched.',summary['digest'])
