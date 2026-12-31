"""Real ScienceQA question--image pairing, not question-answer accuracy. Requires NumPy.
Uses a training-only pair regressor with fixed attribution and update rules.
Run on precomputed score inputs with: python retrieval.py --scores
"""
from pathlib import Path
import csv,json,sys,os,numpy as np
O=Path(__file__).resolve().parent/'evidence'
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def write(f,rows):
 with (O/f).open('w',encoding='utf8',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def predict():
 a=np.load(O/'features.npz',allow_pickle=False)
 x=a['train_full'];v=a['train_image']
 mean=v.mean(0);sd=np.maximum(v.std(0),1e-6)
 y=norm((v-mean)/sd)
 w=x.T@np.linalg.solve(x@x.T+np.eye(len(x)),y)
 output={}
 for split in ['val','test']:
  ids=a[split+'_pid'];V=norm((a[split+'_image']-mean)/sd).reshape(-1,4,y.shape[1])
  for mode in ['early','full']:
   Z=norm(a[split+'_'+mode]@w).reshape(-1,4,y.shape[1])
   output[split+'_'+mode]=(Z@V.transpose(0,2,1)).reshape(-1,4)
  output[split+'_pid']=ids
 np.savez_compressed(O/'coefficients.npz',w=w,mean=mean,scale=sd)
 np.savez_compressed(O/'inputs.npz',**output)
def score(u,v,tau):
 if tau==0:return v
 if tau==np.inf:return u
 return v+np.exp(-1/tau)*(u-v)
def probability(x):
 p=np.exp(x-x.max(axis=1,keepdims=True));return p/p.sum(1,keepdims=True)
def acc(z):
 return z.argmax(1)==np.arange(len(z))%4
def main():
 a=np.load(O/'inputs.npz',allow_pickle=False)
 tau_grid=[.1,.5,1.5]
 dev=[acc(score(a['val_early'],a['val_full'],t)).mean() for t in tau_grid]
 tau=tau_grid[np.argmax(dev)]
 u,v,ids=[a['test_'+s] for s in ['early','full','pid']]
 n=len(u);idx=np.arange(n);gold=idx%4
 z=score(u,v,tau)
 # 12 classical RK4 steps and 48 exact frozen-drive updates, tracking the same logits.
 c=u.copy();d=u.copy()
 for i in range(12):
  k1=(v-c)/tau;k2=(v-c-k1/24)/tau;k3=(v-c-k2/24)/tau;k4=(v-c-k3/12)/tau
  c+=(k1+2*k2+2*k3+k4)/72
 for i in range(48):d=v+(d-v)*np.exp(-1/(48*tau))
 early=acc(u);late=acc(z);instant=acc(v);top=z.argmax(1)
 def ptrue(s):return probability(s)[idx,gold]
 # Mask one standardized feature vector, which sets the two corresponding scores to zero.
 base=ptrue(z);drop=[]
 for col in range(4):
  masked=z.copy();masked[:,col]=0
  drop.append(base-ptrue(masked))
 all_d=np.stack(drop,1)
 selected=all_d[idx,top];uniform=all_d.mean(1)
 groups=np.arange(n//4);reps=np.random.default_rng(9021).integers(len(groups),size=(10000,len(groups)))
 def interval(diff):
  m=diff.reshape(-1,4).mean(1);sim=m[reps].mean(1)
  return [float(diff.mean()),*np.percentile(sim,[2.5,97.5]).tolist()]
 rows=[]
 cases={}
 for i in range(n):
  key=('hit' if early[i] else 'miss')+'_to_'+('hit' if late[i] else 'miss')
  row=dict(pid=int(ids[i]),group=i//4,candidates=' '.join(map(str,ids[(i//4)*4:(i//4+1)*4])),gold_position=i%4,initial=int(u[i].argmax()),final=int(top[i]),instant=int(v[i].argmax()),rk4=int(c[i].argmax()),discrete=int(d[i].argmax()),transition=key,source_probability=base[i],drop_top=selected[i],drop_uniform=uniform[i])
  rows.append(row)
  if key not in cases or int(ids[i])<cases[key]['pid']:cases[key]=row
 write('predictions.csv',rows);write('cases.csv',list(cases.values()))
 result=dict(tau_grid=tau_grid,dev_hit_fraction=dev,tau_selected=tau,n=n,groups=n//4,early=int(early.sum()),instant=int(instant.sum()),persistent=int(late.sum()),
 corrected=int((late&~early).sum()),lost=int((early&~late).sum()),still_wrong=int((~late&~early).sum()),persistent_vs_early_pp=interval(100*(late.astype(float)-early)),
 persistent_vs_instant_pp=interval(100*(late.astype(float)-instant)),delta_top=float(selected.mean()),delta_uniform=float(uniform.mean()),difference=interval(selected-uniform),
 rk4_vs_exact_labels=int((c.argmax(1)!=top).sum()),discrete_vs_exact_labels=int((d.argmax(1)!=top).sum()),rk4_max_diff=float(abs(z-c).max()),discrete_max_diff=float(abs(z-d).max()),test_correct_by_tau=[int(acc(score(u,v,t)).sum()) for t in tau_grid])
 print(result,flush=True)
 (O/'summary.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
 if '--scores' not in sys.argv:predict()
 main()
