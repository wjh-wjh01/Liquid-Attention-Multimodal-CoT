"""Verify paired test predictions, validation selection and recompute the fixed-fit interval."""
import sys,csv,json,hashlib,math
from pathlib import Path as P
from collections import defaultdict
import numpy as np
if not __debug__:raise RuntimeError('Run without -O')
def rows(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def gold(e,name):
 vs=[r for r in rows(e/name)if r['method']=='rk4'and r['seed']=='13'and r.get('step','2250')=='2250']
 d={r['question_id']:(r['image_group'],int(r['answer']))for r in vs}
 assert len(vs)==len(d)==(2017 if name=='answers.csv'else 1719)
 return d
def compute(folder,e):
 test=gold(e,'answers.csv');dev=gold(e,'validation-answers.csv')
 results=[];cnt=defaultdict(lambda:[0,0]);acc={}
 for s in [13,21,42]:
  pp={}
  for arm in ['carry','reset']:
   metrics={}
   for u in (2250,2500,2750,3000,0):
    data=test if not u else dev
    v=rows(folder/f'{s}-{arm}-{u or "test"}.csv')
    assert len(v)==len(data) and set(data)=={r['id']for r in v}
    for r in v:
     assert data[r['id']]==(r['group'],int(r['answer'])) and int(r['prediction'])>=0 and int(r['correct'])==int(r['prediction']==r['answer'])
     assert int(r['nfe'])==48 and int(r['step'])==(u or max(metrics,key=metrics.get))
    if u:metrics[u]=sum(int(r['correct'])for r in v)
    else:pp[arm]={r['id']:int(r['prediction'])for r in v}
   acc[f'{s}-{arm}']=max(metrics,key=metrics.get)
  c=pp['carry'];r=pp['reset'];w=l=a=b=changed=0
  for i,(g,k)in test.items():
   x=c[i]==k;y=r[i]==k
   w+=x and not y;l+=y and not x;a+=x;b+=y;changed+=c[i]!=r[i]
   cnt[g][0]+=x-y;cnt[g][1]+=1
  assert a-b==w-l
  results.append(dict(seed=s,carry=a,reset=b,win=w,loss=l,changed=changed,net=w-l))
 assert len(cnt)==1799
 z=np.array([cnt[k]for k in sorted(cnt)],dtype=np.int64);assert int(z[:,1].sum())==6051
 rng=np.random.default_rng(728);v=[]
 for _ in range(100):
  m=z[rng.integers(len(z),size=(100,len(z)))].sum(axis=1)
  v.extend(100*m[:,0]/m[:,1])
 lo,hi=np.percentile(v,[2.5,97.5])
 return dict(pp=float(100*z[:,0].sum()/6051),low=float(lo),high=float(hi),pairs=results,selected=acc,draws=10000,groups=1799)
if __name__=='__main__':
 p=P(__file__).resolve().parent;q=compute(p,p.parent)
 assert q==json.loads((p/'result.json').read_bytes())['summary']
 print(json.dumps(q,indent=2))
