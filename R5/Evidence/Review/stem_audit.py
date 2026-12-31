"""Author-side check. Run python3 stem_audit.py PATH_TO_EXTRACTED_REPLICATION_R5 OUTPUT_DIR.
The original 57-template intervals remain the primary reported switch calculation.
This descriptive sensitivity check never resamples trained seeds as independent fits.
"""
from pathlib import Path
import sys,csv,numpy as np,collections,json
if not __debug__: raise ValueError('Run without -O')
base=Path(sys.argv[1])/'Evidence'
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
def rd(x):
 with (base/x).open(encoding='utf-8-sig')as t:return list(csv.DictReader(t))
st={x['qid']:x for x in rd('Retention/stems.csv')}
U=[x for x in st.values() if int(x['training_count'])==0]
print('Unseen-stem questions / distinct stems:',len(U),len({x['stem']for x in U}))
assert len(U)==647 and len({x['stem']for x in U})==541
items=rd('History/Diagnostics/items.csv')
assert len(st)==len(items)==2017
assert all((int(st[x['id']]['training_count'])>0)==bool(int(x['known_stem']))for x in items)
pairs=rd('Training/switch-design.csv')
assert len(pairs)==93
ids={r[k]for r in pairs for k in ('a','b')}
assert len(ids)==186 and all(st[r['a']]['stem']==st[r['b']]['stem'] for r in pairs)
stems=sorted({int(st[k]['stem']) for k in ids})
assert len(stems)==14 and all(int(st[k]['training_count'])>0 for k in ids)
assert len({st[x['id']]['stem'] for x in items if x['selected_four']=='1'})==8
allr=[r for r in rd('Revision/paired/choices.csv') if r['method']=='rk4']
assert len(allr)==558 and len({r['template'] for r in allr})==57
assert {r['new_id'] for r in allr}==ids
valid=[r for r in allr if r['choice_24']!=r['new_key']]
assert len(valid)==487
bothmiss=[r for r in valid if r['choice_24']!=r['old_key']]
print('Pairs, items, templates, stems, eligible trials, misses of both keys, pairs where both keys missed:',len(pairs),len(ids),len({r['template'] for r in allr}),len(stems),len(valid),len(bothmiss),len({r['pair'] for r in bothmiss}))
data=[]
for stem in stems:
 g=[r for r in valid if int(st[r['new_id']]['stem'])==stem]
 def correct(arm,i):return sum(r[arm+'_'+str(i)]==r['new_key'] for r in g)
 row={'stem_id':stem,'train_count':int(st[g[0]['new_id']]['training_count']),'eligible':len(g)}
 for i in (28,48):
  row['carry_'+str(i)]=correct('carry',i);row['reset_'+str(i)]=correct('reset',i)
  row['net_'+str(i)]=correct('carry',i)-correct('reset',i)
 data.append(row)
assert all(r['net_28']<0 for r in data)
big=sorted(data,key=lambda x:x['net_28'])[:2]
print('Two largest early net losses / 14 stem groups:',sum(r['eligible']for r in big),sum(r['net_28']for r in big))
print('Remaining 12 groups:',sum(r['eligible']for r in data if r not in big),sum(r['net_28']for r in data if r not in big))
with (out/'stem_groups.csv').open('w',encoding='utf-8-sig',newline='')as t:
 w=csv.DictWriter(t,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
mat=np.array([[r['eligible'],r['net_28'],r['net_48']]for r in data])
rng=np.random.default_rng(728)
u=mat[rng.integers(len(mat),size=(10000,len(mat)))].sum(axis=1)
ci=np.percentile(100*u[:,1:]/u[:,:1],[2.5,97.5],axis=0).T
print('n, net_28, net_48:',mat.sum(axis=0).tolist())
print('Carry minus reset, percentage points. Stem-clustered paired percentiles, fixed fits, 10000 draws (seed 728):')
for i,step in enumerate((28,48)):
 print(step,round(100*mat[:,i+1].sum()/mat[:,0].sum(),3),ci[i].round(3).tolist())
print('Exploratory. Not new data, new seeds or confirmation on unseen stems.')

