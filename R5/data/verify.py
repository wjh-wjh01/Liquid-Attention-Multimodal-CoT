"""Read-only verification of Sections S7 through S12. Run with Python 3.12 and NumPy."""
import csv, json
from collections import Counter
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
def table(name):
 with (D/name).open(encoding='utf8',newline='') as fp:return list(csv.DictReader(fp))
def get(name):return json.loads((D/name).read_text(encoding='utf8'))
def near(actual,want):assert abs(actual-want)<0.00501,(actual,want)
g32=table('analysis/graph_results/test.csv')
g48=table('analysis/budget48/run_48/predictions.csv')
assert (len(g32),len(g48))==(9216,4608)
def panel(rows,field,idx,miss,hit):
 methods=set(r[field] for r in rows)
 assert len({(r[field],r['seed'],r[idx]) for r in rows})==len(rows)==2304*len(methods)
 out={}
 for mode in methods:
  x=np.full((3,768),np.nan)
  for r in rows:
   if r[field]==mode:x[[13,21,42].index(int(r['seed'])),int(r[idx])]=miss+hit*int(r['exact4' if field=='model' else 'set_wrong'])
  assert np.isin(x,[0,1]).all()
  out[mode]=x
 return out
a=panel(g32,'model','graph',0,1);b=panel(g48,'mode','item_id',1,-1)
for panel,values in [(a,dict(RK4=96.22,Discrete=95.40,Instant=98.78,DP54=98.57)),(b,dict(RK4=94.66,Discrete=95.01))]:
 for name,t in values.items():near(100*panel[name].mean(),t)
da=a['RK4']-a['Discrete'];db=b['RK4']-b['Discrete']
assert (da.mean(1)>0).all() and (db.mean(1)<0).all()
near((db-da).mean()*100,-1.17)
assert sum(r['model']=='RK4' and r['exact4']=='0' and r['query_hit']=='1' for r in g32)==84
assert sum(r['mode']=='RK4' and r['set_wrong']=='1' and r['query_wrong']=='0' for r in g48)==119
print('Graph panels verified. The ranking reverses for all three paired seeds.')
z=np.load(D/'analysis/query_results/readout.npz',allow_pickle=False)
truth=z['truth'][:,3];q=z['query'];idx=np.arange(len(q));counter=[]
for seed in ['13','21','42']:
 h=z['H_'+seed][:,3]
 t=get('analysis/query_results/fits.json')[seed]['readouts'][3]['threshold']
 w=z['coef_'+seed+'_4'];bias=z['bias_'+seed+'_4']
 raw=h>0;pred=(h@w+bias)>t
 assert (pred==z['state_'+seed+'_4']).all()
 assert (raw==z['sign_'+seed+'_4']).all()
 query=raw[idx,q]==truth[idx,q];exact=(pred==truth).all(1)
 counter.append([query.sum(),exact.sum(),(raw==truth).all(1).sum(),(~exact&query).sum(),((pred[z['permutation']]==truth).all(1)).sum()])
total=np.sum(counter,axis=0)
for count,expected in zip(total,[99.52,55.60,92.27,None,8.29]):
 if expected is not None:near(100*count/2304,expected)
assert total[3]==1012
print('Single-query training and readouts verified against frozen thought arrays.')
inc=table('visual/evidence/inclusion.csv')
assert len(inc)==5000 and len(set(r['pid'] for r in inc))==5000
eligible=[r for r in inc if r['status']=='retain']
assert len(set(r['source_rgb_sha256'] for r in eligible))==2130
test=table('visual/evidence/predictions.csv')
assert set(r['pid'] for r in test)==set(r['pid'] for r in eligible if r['split']=='test')
assert len(test)==776
f=np.load(D/'visual/evidence/inputs.npz',allow_pickle=False)
u=f['test_early'];v=f['test_full'];scores=v+(u-v)*np.exp(-10)
counts=Counter()
for i,r in enumerate(test):
 assert int(r['pid'])==f['test_pid'][i]
 assert r['candidates'].split()[i%4]==r['pid']
 assert r['final']==r['instant']==r['discrete']==r['rk4']==str(scores[i].argmax())
 assert int(r['initial'])==u[i].argmax()
 counts[(int(r['initial'])==i%4,int(r['final'])==i%4)]+=1
assert counts=={(True,True):608,(False,True):47,(True,False):15,(False,False):106}
for r in table('visual/evidence/cases.csv'):
 assert int(r['pid'])==min(int(t['pid']) for t in test if t['transition']==r['transition'])
print('ScienceQA inclusion, transitions, solver predictions and case choices verified.')
print('PASS')


import collections
for rows,f in [(g32,32),(g48,48)]:
 for name in ['RK4','Discrete']:
  d=[r for r in rows if r.get('model',r.get('mode'))==name]
  print(f,name,Counter((int(r['degree']), int(r['exact4']) if f==32 else 1-int(r['set_wrong']),int(r['query_hit']) if f==32 else 1-int(r['query_wrong'])) for r in d))
for x in [a,b]:
 print('paired', Counter(zip(x['RK4'].ravel(),x['Discrete'].ravel())))
 print('by degree', (100*(x['RK4']-x['Discrete']).mean(0).reshape(3,256).mean(1)).tolist())
print('dp54',{i:np.mean([float(r['calls']) for r in g32 if r['model']=='DP54' and int(r['degree'])==i]) for i in [1,2,3]})
