"""Portable audit of the text controls. Reads only the adjacent evidence files."""
from pathlib import Path as P
import hashlib,json,math,gzip,csv,io,sys
import numpy as np
from collections import defaultdict
assert __debug__
S=(13,21,42);A=('rk4','discrete');BASE=('original','library','rewrite');NEW=('short_before','short_after','long_before','long_after','wording_a','wording_b')
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def paired(left,right,clean_l,clean_r):
 return [int(clean_l and not left),int(clean_r and not right),int(left and not clean_l),int(right and not clean_r),int(left)-int(clean_l)-int(right)+int(clean_r),int(clean_l and clean_r),int(clean_l and clean_r and left),int(clean_l and clean_r and right)]
def contrasts(job):
 if job=='crossover':
  return [('solver_R','rr','rd'),('solver_D','dr','dd'),('weights_R','rr','dr'),('weights_D','rd','dd'),('native','rr','dd')]
 if job=='expanded':return [('native','rr','dd')]
 return [('history','rr','ii'),('discrete_ref','dd','ii')]
def run(d,export=False):
 data=read(d/'design.json');jobs=data['jobs'];assert jobs in (['crossover'],['crossover','expanded'],['crossover','expanded','instant'])
 def emit(fn,b):
  if export:(d/fn).write_bytes(b)
  else:assert (d/fn).read_bytes()==b,fn
 def table(n,r):
  f=io.StringIO(newline='');w=csv.DictWriter(f,list(r[0]));w.writeheader();w.writerows(r);emit(n,f.getvalue().encode('utf-8-sig'))
 assert sha(d/'inputs.csv')==data['inputs'] and sha(d/'stems.csv')==data['stems']
 with (d/'inputs.csv').open(encoding='utf-8-sig')as f:
  idx=defaultdict(dict)
  for r in csv.DictReader(f):
   k=r['condition'];q=r['id'];assert q not in idx[k]
   idx[k][q]=r
 assert set(idx)==set(BASE+NEW)
 qids=sorted(idx['original'])
 with (d/'stems.csv').open(encoding='utf-8-sig')as f:groups={r['qid']:r for r in csv.DictReader(f)}
 assert len(qids)==2017 and groups.keys()==set(qids)
 for k,b in idx.items():
  assert set(b)==({q for q in qids if groups[q]['rule']} if k in ('rewrite','wording_a','wording_b')else set(qids))
  assert len(b)==(930 if k in ('rewrite','wording_a','wording_b')else 2017)
  for q,r in b.items():assert all(r[x]==idx['original'][q][x]for x in ('gold','group','options')) and int(r['tokens'])<=4096
 parent={q:q for q in qids}
 def root(q):
  while parent[q]!=q:q=parent[q]
  return q
 for src,field in [(groups,'stem'),(idx['original'],'group')]:
  seen={}
  for q in qids:
   u,v=sorted([root(q),root(seen.setdefault(src[q][field],q))]);parent[v]=u
 name,ix=np.unique([root(q) for q in qids],return_inverse=True);assert len(name)==568
 g=dict(zip(qids,ix))
 answers={};by=[];summary=[];strict=[];nums=[];skill=[]
 for job in jobs:
  p=d/(job+'.jsonl.gz');assert sha(p)==data['journals'][job]
  arms={'crossover':['rr','rd','dr','dd'],'expanded':['rr','dd'],'instant':['ii']}[job]
  kinds=NEW if job=='expanded'else BASE
  expected={(a,s,k) for a in arms for s in S for k in kinds}
  counts=defaultdict(int)
  with gzip.open(p,'rt')as f:
   for line in f:
    r=json.loads(line);fit=r['fit'];m=fit['method'];s=fit['seed'];sol=fit['solver'];k=fit['condition'];q=r['id']
    assert m in A+('instant',) and sol in A+('instant',) and fit['job']==job and fit['frozen']==data['protocol']
    tag=(m[0]+sol[0],s,k);assert tag in expected
    sel=data['models'][m+'-'+str(s)];assert fit['selected']==sel['step'] and fit['weights']==sel['weights']
    t=idx[k][q];v=r['choice_log_likelihoods'];a=r['answer']
    assert t['group']==r['group'] and int(t['gold'])==a and len(v)==int(t['options']) and all(map(math.isfinite,v))
    assert v.index(max(v))==r['prediction'] and r['correct']==(r['prediction']==a) and r['prompt_sha256']==t['prompt_sha256']
    assert r['device']=='RTX 5090' and r['nfe']==48 and r['steps']==(48 if sol=='discrete' else 12) and r['extra']==r['rejected']==r['restarts']==0 and r['latency_ms']>0 and r['peak_bytes']>0
    if sol=='instant':assert r['temperatures']==r['scores']==48
    dest=answers.setdefault(tag,{});assert q not in dest and r['index']==len(dest);dest[q]=int(r['correct']);counts[tag]+=1
  assert set(counts)==expected and all(set(answers[t])==set(idx[t[2]])for t in expected)
  for label,l,r in contrasts(job):
   family=kinds if job=='expanded'else kinds[1:]
   for k in family:
    agg=np.zeros((568,2));rows=[];cats=defaultdict(list)
    for s in S:
     arr=[]
     for q in idx[k]:
      x=paired(*(answers[a,s,b][q] for b in (k,'original')for a in (l,r)))
      agg[g[q]]+=[x[4],1];arr.append(x);cats[groups[q]['skill']].append(x)
     rows.append(arr)
    names='lost_left lost_right fixed_left fixed_right net common retained_left retained_right'.split()
    for s,arr in zip([*S,'all'],[*rows,sum(rows,[])]):
     stat=dict(zip(names,map(int,np.sum(arr,axis=0))))
     assert stat['net']==stat['lost_right']-stat['lost_left']+stat['fixed_left']-stat['fixed_right']
     rec=dict(study=job,contrast=label,left=l,right=r,condition=k,seed=s,trials=len(arr),**stat,pp=round(100*stat['net']/len(arr),6))
     by.append(rec)
     if s=='all':summary.append(dict(rec));nums.append(agg)
    for cat,v in sorted(cats.items()):skill.append(dict(study=job,contrast=label,condition=k,skill=cat,trials=len(v),**dict(zip(names,map(int,np.sum(v,axis=0))))))
   for omit in [False,True]:
    ids=[q for q in idx['rewrite']if all(answers[a,s,'original'][q]for a in (l,r)for s in S) and (not omit or groups[q]['skill']not in ('Identify the Thirteen Colonies','Oceans and continents','Identify oceans and continents'))]
    correct=[sum(all(answers[a,s,k][q]for s in S for k in family) for q in ids)for a in (l,r)]
    strict.append(dict(study=job,contrast=label,omit_three=omit,n=len(ids),left=correct[0],right=correct[1],net=correct[0]-correct[1]))
 mat=np.column_stack(nums);rng=np.random.default_rng(728);draws=[]
 for _ in range(100):
  w=np.array([np.bincount(x,minlength=568)for x in rng.integers(0,568,(100,568))])
  v=w@mat;assert (v[:,1::2]>0).all()
  draws.append(100*v[:,::2]/v[:,1::2])
 for row,(lo,hi) in zip(summary,np.percentile(np.vstack(draws),[2.5,97.5],axis=0).T,strict=True):row.update(low=round(float(lo),6),high=round(float(hi),6))
 table('paired.csv',by);table('by-skill.csv',skill);table('intervals.csv',summary);table('strict.csv',strict)
 result=dict(protocol=data['protocol'],journals=data['journals'],rows=summary,strict=strict,observations=sum(len(a)for a in answers.values()))
 emit('summary.json',json.dumps(result,sort_keys=True,ensure_ascii=False,indent=1).encode());return result
if __name__=='__main__':
 assert not sys.argv[1:]
 print('Verified paired text controls',run(P(__file__).resolve().parent)['observations'])
