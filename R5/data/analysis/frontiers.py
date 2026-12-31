"""Exhaustive code-level diagnostic. No learned model or test outputs are loaded."""
from itertools import combinations
from collections import Counter
from pathlib import Path
import csv
import numpy as np

def evaluate(n=16,d=32):
    seeds=(13,21,42)
    # The fixed node codebook of each seed is reused at every cardinality.
    codes={s:np.random.Generator(np.random.PCG64(s)).integers(0,2,size=(n,d),dtype=np.int64)*2-1 for s in seeds}
    for k in (1,2,4,8):
        sets=list(combinations(range(n),k))
        y=np.zeros((len(sets),n),np.int64)
        y[np.arange(len(sets))[:,None],np.array(sets)]=1
        sums=Counter(sum(a) for a in sets)
        # With known k, scalar means coincide exactly when the integer sums agree.
        assert len(sums)==k*(n-k)+1
        # Dot products of means against one-hot candidates are the membership vector/k.
        assert np.all((y/k>1/(2*k))==y)
        for seed,c in codes.items():
            # Unnormalized integer scores avoid floating point tie artefacts.
            # For normalized +/- 1/sqrt(d) node codes, scores are scaled by d*k.
            z=y@c
            scores=z@c.T
            pred=(2*scores>d)
            tp=int((pred & (y==1)).sum());fp=int((pred & (y==0)).sum())
            fn=int((~pred & (y==1)).sum())
            exact=int(np.all(pred==y,axis=1).sum())
            unique=len(np.unique(z,axis=0))
            yield dict(k=k,subsets=len(y),seed=seed,scalar_unique=len(sums),
                scalar_ceiling_pct=100*len(sums)/len(y),onehot_exact_pct=100.,
                sign_unique=unique,sign_exact=exact,sign_exact_pct=100*exact/len(y),
                sign_micro_f1_pct=200*tp/(2*tp+fn+fp),sign_recall_pct=100*tp/(tp+fn),
                sign_tp=tp,sign_fp=fp,sign_fn=fn)

def main():
    result=list(evaluate())
    with Path(__file__).with_name('frontiers.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader();w.writerows(result)
    print('k | subsets | scalar unique | min unique sign | scalar ceiling | one-hot | sign exact (mean, SD) | micro-F1 | recall')
    for k in (1,2,4,8):
        rows=[r for r in result if r['k']==k]
        r=rows[0]
        print(k,r['subsets'],r['scalar_unique'],min(t['sign_unique'] for t in rows),
              round(r['scalar_ceiling_pct'],4),100,
              *[(field,round(float(np.mean([t[field] for t in rows])),4),
                    round(float(np.std([t[field] for t in rows],ddof=1)),4))
                for field in ('sign_exact_pct','sign_micro_f1_pct','sign_recall_pct')])
if __name__=='__main__':main()

