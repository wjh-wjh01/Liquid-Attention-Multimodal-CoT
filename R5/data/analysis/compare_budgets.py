"""Paired sensitivity of the fourth-hop RK4 minus discrete difference across budgets."""
from pathlib import Path
import csv,json
import numpy as np
p=Path(__file__).resolve().parent
def panel(fn):
 with fn.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
 x=np.full((2,3,768),np.nan)
 for r in rows:
  mode=r.get('mode',r.get('model'))
  if mode not in ['RK4','Discrete']:continue
  i=['RK4','Discrete'].index(mode);j=[13,21,42].index(int(r['seed']));k=int(r.get('graph',r.get('item_id')))
  assert np.isnan(x[i,j,k])
  x[i,j,k]=int(r['exact4']) if 'exact4' in r else 1-int(r['set_wrong'])
 assert np.isfinite(x).all()
 return x
def main():
 a=panel(p/'graph_results/test.csv');b=panel(p/'budget48/run_48/predictions.csv')
 raw=np.load(p/'graph_results/states.npz',allow_pickle=False);extra=np.load(p/'budget48/run_48/states.npz',allow_pickle=False)
 for old,new in [('query','query'),('degree','degree'),('target','truth')]:assert np.array_equal(raw[old],extra[new])
 d=raw['degree'];x=100*(a[0]-a[1]);y=100*(b[0]-b[1])
 z=y-x
 rng=np.random.default_rng(70201);boot=np.zeros(10000)
 for deg in (1,2,3):
  c=z[:,d==deg].mean(0);boot+=rng.choice(c,size=(10000,len(c))).mean(1)/3
 res={'seed_order':[13,21,42],'gap32_pp':x.mean(1).tolist(),'gap48_pp':y.mean(1).tolist(),'interaction_pp':float(z.mean()),'CI_95':np.percentile(boot,[2.5,97.5]).tolist()}
 print(res);(p/'budget_shift.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
