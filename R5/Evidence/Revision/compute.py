"""Run with Python 3 and NumPy: python3 compute.py R5_ROOT NEW_OUTPUT_DIRECTORY.
Post-review exploratory analyses from archived predictions. No weights, network or GPU.
"""
from pathlib import Path
import sys,gzip,csv,json,hashlib
import numpy as np
R=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
assert R!=out and R not in out.parents
out.mkdir(exist_ok=True,parents=True)
inputs={}
def src(rel):
 p=R/rel
 inputs[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
 return p
def write(name,header,data):
 with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(header.split());w.writerows(data)
seeds=[13,21,42]; times=list(range(28,49,4))
series=[];events=[];q={}
for method in ['rk4','discrete']:
 groups=set();keys=set();a=[]
 for s in seeds:
  f=src(f'Evidence/Visual/{method}-{s}-switch.jsonl.gz')
  for line in gzip.open(f,'rt'):
   x=json.loads(line);g=x['template'];groups.add(g);b=x['answer_B']
   key=(s,x['id'],x['to']);assert key not in keys;keys.add(key)
   runs=[next(t for t in x['traces'] if t['cut']==24 and t['mode']==m)for m in ['carry','reset']]
   assert runs[0]['initial']['prediction']==runs[1]['initial']['prediction']
   assert all([z['nfe'] for z in t['after']]==times for t in runs)
   if runs[0]['initial']['prediction']==b:continue
   z=np.array([[int(h['prediction']==b)for h in t['after']]for t in runs])
   a.append((s,g,z));events.append([method,*key,g,b,runs[0]['initial']['prediction'],*z.ravel()])
 assert len(keys)==558 and len(groups)==57
 tags=sorted(groups);mat=np.zeros((len(tags),13),int)
 for s,g,z in a:mat[tags.index(g)]+=np.r_[1,z.ravel()]
 ix=np.random.default_rng(728).integers(0,len(tags),(10000,len(tags)))
 sim=mat[ix].sum(1);assert sim[:,0].min()>0
 ci=np.percentile(100*(sim[:,1:7]-sim[:,7:])/sim[:,0:1],[2.5,97.5],axis=0)
 for seed in ['all']+seeds:
  data=np.stack([z for s,g,z in a if seed=='all' or seed==s]);n=len(data)
  for i,t in enumerate(times):
   u,v=data[:,:,i].T; b=int((u*v).sum());l=int(u.sum());r=int(v.sum())
   series.append([method,seed,t,n,l,r,b,l-b,r-b,n-l-r+b,round(100*(l-r)/n,6),*([round(v,6)for v in ci[:,i]] if seed=='all' else ['',''])])
 q[method]=[r for r in series if r[0]==method and r[1]=='all']
assert q['rk4'][0][3:6]==[487,265,395] and q['rk4'][-1][6:10]==[408,3,3,73]
write('switch_trajectory','model seed nfe eligible carry reset both only_carry only_reset neither delta_pp lo95 hi95',series)
write('switch_events','model seed old_id new_id template answer_B initial '+' '.join(f'{m}_{t}'for m in ['carry','reset']for t in times),events)
# Cross-method sensitivity. Same directions and seeds initially missing B under both fits.
maps={m:{tuple(row[1:4]):row for row in events if row[0]==m} for m in ['rk4','discrete']}
shared=sorted(maps['rk4'].keys() & maps['discrete'].keys())
mats=np.zeros((len(tags),25),int)
for k in shared:
 r,d=[maps[method][k] for method in ('rk4','discrete')]
 assert r[4:6]==d[4:6]
 mats[tags.index(r[4])]+=np.array([1]+r[7:]+d[7:])
z=mats.sum(0);a=mats[ix].sum(1)
def diff(h):
 return 100*(h[...,1:7]-h[...,7:13]-h[...,13:19]+h[...,19:25])/h[...,0:1]
bounds=np.percentile(diff(a),[2.5,97.5],axis=0)
common=[[t,int(z[0]),*[int(z[1+i+6*j]) for j in range(4)],round(diff(z)[i],6),*bounds[:,i].round(6)]for i,t in enumerate(times)]
write('common','nfe common_n rk4_carry rk4_reset discrete_carry discrete_reset diff_of_diffs_pp lo95 hi95',common)
q['common']=common
d=np.load(src('data/visual/evidence/inputs.npz'))
rows=list(csv.DictReader(src('data/visual/evidence/predictions.csv').open()))
assert len(rows)==776
y=np.array([int(t['gold_position'])for t in rows]);p=d['test_pid'].astype(int)
assert np.array_equal(p,[int(t['pid'])for t in rows])and np.array_equal(y,np.arange(776)%4)
e,f=d['test_early'],d['test_full'];init=e.argmax(1);end=f.argmax(1)
lo,hi=[(f+(e-f)*np.exp(-1/tau)).argmax(1)for tau in (.1,1.5)]
assert (init==[int(t['initial']) for t in rows]).all()
tab=[]
for flag in [False,True]:
 mask=init==y if flag else init!=y
 u,v=lo[mask]==y[mask],hi[mask]==y[mask]
 tab.append([int(flag),len(u),int(u.sum()),int(v.sum()),*[int(z.sum())for z in (u&v,u&~v,~u&v,~u&~v)]])
special=(init!=y)&(end!=y)&(hi==y)&(lo!=y)
assert set(p[special])=={3788,5421,7805}and (init[special]!=end[special]).all()
q['retrieval']=tab
write('retrieval_pairs','pid gold initial full tau0.1 tau1.5',zip(p,y,init,end,lo,hi))
write('retrieval','initial_correct n short long both short_only long_only neither',tab)
d=np.load(src('data/analysis/query_results/readout.npz'));truth=d['truth'][:,3,:].astype(bool)
assert truth.shape==(768,16)
tab=[]
for name,mask in [('degree3',d['degree']==3),('all16',(d['degree']==3)&truth.all(1)),('other',(d['degree']==3)&~truth.all(1))]:
 for seed in seeds+['all']:
  ss=seeds if seed=='all' else [seed]
  tab.append([name,seed,int(mask.sum()),len(ss)*int(mask.sum()),int(truth[mask].all(1).sum())*len(ss),*[sum(int((d[f'{key}_{s}_4'][mask]==truth[mask]).all(1).sum())for s in ss)for key in ('state','shift','sign')]])
assert tab[-1][3:]==[579,0,37,0,453]
write('readout','scope seed graphs n predict_all ridge shifted native',tab);q['graph']=tab
rows=list(csv.DictReader(src('Evidence/Consistency/questions.csv').open()))
assert len({r['question_id']for r in rows})==2017 and len({r['image_group']for r in rows})==1799
x={m:np.array([[r[m+str(s)]==r['gold']for s in seeds]for r in rows])for m in 'RDMI'}
q['models']={m:[int(v.sum()),round(float(100*v.mean()),5),int(v.all(1).sum()),*v.sum(0).astype(int).tolist()]for m,v in x.items()}
assert sum(6051-v[0]for v in q['models'].values())==2750
write('models','model correct accuracy_pct all3 correct13 correct21 correct42',[[m]+v for m,v in q['models'].items()])
q['cross']={}
cross=list(csv.DictReader(src('Evidence/CrossSolver/changes-by_seed.csv').open()))
for h in sorted(set(r['host']for r in cross)):
 sel=[int(r['changes'])for r in cross if r['host']==h and r['axis']=='solver']
 assert len(sel)==6
 q['cross'][h]=[sum(sel),6*2017,max(sel)]
q['inputs']=inputs
(out/'results.json').write_text(json.dumps(q,indent=2))
print({k:v for k,v in q.items()if k!='inputs'})
