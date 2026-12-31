"""Recheck the reported effects and exploratory sensitivity. Python 3.10+ & NumPy. No model or network."""
import sys,csv,json,statistics
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
if not __debug__:raise ValueError('Keep Python assertions enabled')
base=Path(sys.argv[1]);e=base/'Evidence'; out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def rd(s):
 with (e/s).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def get(s):return json.loads((e/s).read_bytes())
def save(name,d):
 with (out/name).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(d[0]));w.writeheader();w.writerows(d)
a=rd('History/Diagnostics/items.csv');b={r['qid']:r for r in rd('Retention/stems.csv')}
g={r['question_id']:r for r in rd('Consistency/questions.csv')}
assert len(a)==len(b)==len(g)==2017 and set(b)==set(g)==set(r['id']for r in a)
ss=['13','21','42']
runs=get('Training/receipts/runs.json');h=get('History/result.json')
v=get('History/Diagnostics/summary.json')
for r in a:
 q=r['id'];r['stem']=b[q]['stem'];ans=r['gold'];t=g[q]
 assert ans==t['gold'] and t['image_group']==r['image_group'] and int(r['known_stem'])==int(int(b[q]['training_count'])>0)
 r['delta']=[int(r['carry_'+s]==ans)-int(r['reset_'+s]==ans)for s in ss]
 assert r['delta']==[int(r['net_'+s])for s in ss]
 r['solver']=[int(t['R'+s]==ans)-int(t['D'+s]==ans) for s in ss]
assert [sum(r['solver'][j]for r in a)for j in range(3)]==[-1,2,19]
assert [sum(r['delta'][j]for r in a)for j in range(3)]==[79,78,51]
def label(keys):
 parents={q:q for q in g}
 def root(q):
  while parents[q]!=q:
   parents[q]=parents[parents[q]];q=parents[q]
  return q
 lookup={}
 for r in a:
  q=r['id']
  for k in keys:
   loc=k,r[k];peer=lookup.setdefault(loc,q);x,y=sorted((root(q),root(peer)));parents[y]=x
 return {q:root(q)for q in g}
def ci(sub,labels,contrast):
 val=defaultdict(lambda:[0,0])
 for r in sub:
  z=val[labels[r['id']]];z[0]+=sum(r[contrast]);z[1]+=3
 m=np.array([val[k]for k in sorted(val)],dtype=np.int64)
 rng=np.random.default_rng(728);res=[]
 for _ in range(100):
  idx=rng.integers(len(m),size=(100,len(m)))
  z=m[idx].sum(axis=1);res.extend(100*z[:,0]/z[:,1])
 return len(m),np.percentile(res,[2.5,97.5]).round(7).tolist()
z=[];sw=[]
for typ,cols in [('image',['image_group']),('image_template',['image_group','template_id']),('image_stem',['image_group','stem'])]:
 labels={r['id']:r['image_group'] for r in a} if typ=='image' else label(cols)
 for scope,sub in [('all',a),('rest',[r for r in a if r['selected_four']=='0']),('newstem',[r for r in a if r['known_stem']=='0'])]:
  if scope!='all'and typ=='image':continue
  n,limits=ci(sub,labels,'delta');nets=[sum(r['delta'][j]for r in sub)for j in range(3)]
  if typ=='image_template':assert limits==v['scope'][scope]['joint_ci']
  if typ=='image':assert limits==[round(h['summary'][i],7)for i in ['low','high']]
  z.append(dict(scope=scope,groups_by=typ,n=len(sub),clusters=n,net13=nets[0],net21=nets[1],net42=nets[2],delta_pp=round(100*sum(nets)/(3*len(sub)),7),lower=limits[0],upper=limits[1]))
 print(z[-1],flush=True)
assert [v['clusters'] for v in z]==[1799,1587,1407,452,568,562,391]
print('Solver',ci(a,{r['id']:r['image_group'] for r in a},'solver'));save('cluster_sensitivity.csv',z)
for k in ('0','1'):
 p=[r for r in a if r['known_stem']==k];print('seen stem',k,len(p),sum(sum(r['delta']) for r in p))
t=[r for r in a if int(r['selected_four'])];assert len(t)==242 and len({r['stem']for r in t})==8 and all(int(r['known_stem'])for r in t)
assert sum(sum(r['delta'])for r in t)==139
assert sum(float(r['p_holm'])<.05 for r in rd('History/Diagnostics/skills.csv'))==2
p=rd('Revision/paired/choices.csv')
assert len(p)==1116
for m in ('rk4','discrete'):
 allm=[r for r in p if r['method']==m];miss=[r for r in allm if r['choice_24']!=r['new_key']]
 assert len(allm)==558 and all(int(r['miss'])==(r in miss)for r in allm)
 assert len({r['template'] for r in allm})==57 and len({r['pair'] for r in allm})==93
 def right(r,k,t):return int(r[f'{k}_{t}']==r['new_key'])
 for tag,sub in [('all',allm),('miss',miss),('matched',[r for r in allm if r['shared_miss']=='1']),('old_correct',[r for r in miss if r['choice_24']==r['old_key']]),('both_wrong',[r for r in miss if r['choice_24']!=r['old_key']])]:
  cnt=[sum(right(r,k,t) for r in sub)for t in [28,48]for k in ['carry','reset']]
  def first(r,k):return next((t for t in range(28,49,4) if right(r,k,t)),99)
  fr=[(first(r,'carry'),first(r,'reset'))for r in sub]
  sw.append(dict(method=m,scope=tag,n=len(sub),carry28=cnt[0],reset28=cnt[1],carry48=cnt[2],reset48=cnt[3],carry_first=sum(u<v for u,v in fr),reset_first=sum(v<u for u,v in fr),same_first=sum(u==v<99 for u,v in fr),neither=sum(u==v==99 for u,v in fr),carry_reverted=sum(first(r,'carry')<99 and not right(r,'carry',48)for r in sub),reset_reverted=sum(first(r,'reset')<99 and not right(r,'reset',48)for r in sub)))
save('switch_counts.csv',sw);print(sw[:2])
prior={(r['run'],r['step']):r['draw_sha256']for r in rd('Training/receipts/steps.csv')}
fits={(r['configuration'],r['seed']):r for r in rd('AllFits/fits.csv')};rerun=[]
for s in ss:
 t=rd(f'History/{s}-carry-updates.csv');j=rd(f'History/{s}-reset-updates.csv')
 tag='rk4-'+s
 assert all(runs[tag]['initial_sha256']==h['checks'][s+'-'+k]['initial']for k in ('carry','reset'))
 assert len(t)==len(j)==3000 and all(l['draw_sha256']==r['draw_sha256']==prior[tag,l['step']] and l['step']==r['step']for l,r in zip(t,j))
 y=rd(f'History/{s}-carry-test.csv')
 assert all(r['answer']==g[r['id']]['gold']and r['group']==g[r['id']]['image_group'] for r in y)
 diff=sum(g[r['id']]['R'+s]!=r['prediction']for r in y)
 n0,n1,n2=[int(fits[k,s]['correct_test'])for k in ['RK4-12','Boundary carry','Boundary reset']]
 rerun.append(dict(seed=s,main_step=fits['RK4-12',s]['validation_update'],carry_step=fits['Boundary carry',s]['validation_update'],changed=diff,n=len(y),carry_minus_main=n1-n0,main_minus_reset=n0-n2,carry_h=sum(float(r['seconds'])for r in t)/3600,reset_h=sum(float(r['seconds'])for r in j)/3600))
print(rerun);print('times',*[statistics.mean(v[k]for v in rerun)for k in ('carry_h','reset_h')]);save('refit.csv',rerun)
assert [r['changed']for r in rerun]==[163,188,156]
for k in ('R','D','M','I','carry','reset'):
 ts=[r['test_percent']for r in fits.values()if r['configuration']=={'R':'RK4-12','D':'Discrete-48','M':'Adapted MCOUT-Multi','I':'Instantaneous RK4','carry':'Boundary carry','reset':'Boundary reset'}[k]]
 assert len(ts)==3 and all(0<=float(y)<=100 for y in ts)
 assert abs(statistics.stdev(map(float,ts))-get('AllFits/summary.json')[k]['sample_sd_pct'])<1e-7
u=rd('AllFits/validation.csv')
assert len(u)==72 and sum(int(t['selected'])for t in u)==18
print('OK')
