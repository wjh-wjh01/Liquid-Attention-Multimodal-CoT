"""Reanalyse the fixed four-image groups. Use Python and NumPy."""
from pathlib import Path
import csv, json
import numpy as np
root=Path(__file__).resolve().parent
src=root/'visual/evidence'
out=root/'paired'
out.mkdir(exist_ok=True)
d=np.load(src/'inputs.npz',allow_pickle=False)
u,v=d['test_early'],d['test_full']
n=len(v)
assert n==776 and u.shape==v.shape==(776,4)
g=np.arange(n)%4
preds=list(csv.DictReader((src/'predictions.csv').open(encoding='utf8')))
assert np.all(d['test_pid']==np.array([int(q['pid']) for q in preds]))
h0=u.argmax(1)==g
inst=v.argmax(1)
assert np.array_equal(inst,[int(q['instant']) for q in preds])
rows=[]
for t in [.1,.5,1.5]:
    z=v+(u-v)*np.exp(-1/t)
    p=z.argmax(1)
    if t==.1: assert np.array_equal(p,[int(q['final']) for q in preds])
    h=(p==g)
    rows.append(dict(tau=t,previous_weight=float(np.exp(-1/t)),recovered=int((~h0&h).sum()),lost=int((h0&~h).sum()),correct=int(h.sum()),changed_top1_vs_instant=int((p!=inst).sum()),gained_vs_instant=int((h&(g!=inst)).sum()),lost_vs_instant=int((~h&(g==inst)).sum())))
def csvfile(name, rows):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
csvfile('sensitivity.csv',rows)
print(rows)
print('mm',np.min(u),np.max(u))
print((src/'summary.json').read_text())
def gap(x):
    return x[np.arange(n),g]-np.where(np.arange(4)==g[:,None],-np.inf,x).max(1)
a,b=gap(u),gap(v+(u-v)*np.exp(-10))
print('margins',a.min(),a.max(),b.min(),b.max(),'ties',sum(a==0),sum(b==0))
csvfile('margins.csv',[dict(id=q['pid'],group=q['group'],early=a[i],final=b[i],outcome=q['transition']) for i,q in enumerate(preds)])
