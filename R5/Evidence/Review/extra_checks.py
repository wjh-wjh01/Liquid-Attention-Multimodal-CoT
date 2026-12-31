"""Validate counts at common update numbers and response provenance. See recheck.py for dependencies."""
import sys,csv,json,collections,zipfile,re
from pathlib import Path as P
if not __debug__: raise ValueError('Enable assertions')
root=P(sys.argv[1]);dest=P(sys.argv[2]);e=root/'Evidence'; h=e/'History'
def read(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
four=set(json.loads((h/'Diagnostics/summary.json').read_text())['discovery'])
groups={r['question_id']:r for r in read(e/'Subgroups/membership.csv')if r['split']=='dev'}
old=read(h/'Diagnostics/validation.csv');new=[]
for seed in [13,21,42]:
 for step in [2250,2500,2750,3000]:
  tmp=[]
  for arm in ['carry','reset']:
   d=read(h/f'{seed}-{arm}-{step}.csv')
   assert len(d)==len(groups)==1719 and {r['id']for r in d}==set(groups)
   assert all(groups[r['id']]['gold']==r['answer']and groups[r['id']]['image_group']==r['group']for r in d)
   tmp.append({r['id']:int(r['answer']==r['prediction'])for r in d})
  for name,f in [('all',lambda k:True),('four',lambda k:groups[k]['skill']in four),('rest',lambda k:groups[k]['skill']not in four)]:
   ids=[k for k in groups if f(k)];c,r=[sum(z[k]for k in ids)for z in tmp]
   ref,=[j for j in old if j['scope']==name and int(j['seed'])==seed and int(j['step'])==step]
   assert (len(ids),c,r,c-r)==tuple(int(ref[k])for k in ('n','carry','reset','net'))
   new.append(dict(seed=seed,step=step,scope=name,n=len(ids),carry=c,reset=r,net=c-r))
with (dest/'matched_dev.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(new[0]));w.writeheader();w.writerows(new)
for name in ['all','four','rest']:
 vals=[x['net']for x in new if x['scope']==name];print(name,'positive',sum(n>0 for n in vals),'range',min(vals),max(vals))
