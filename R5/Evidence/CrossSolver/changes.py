"""Descriptive, post hoc answer changes. Run alongside verify.py. No model or GPU."""
import csv, gzip, hashlib, json, math, statistics
from pathlib import Path
from collections import defaultdict
import io

def need(ok,msg):
    if not ok:raise ValueError(msg)

def compute(root):
    meta=json.loads((root/'results.json').read_bytes())
    src=root/'scores.jsonl.gz'
    need(hashlib.sha256(src.read_bytes()).hexdigest()==meta['scores_sha256'],'score digest')
    rk,di='rk4','discrete'
    groups=defaultdict(dict)
    with gzip.open(src,'rt') as lines:
        for line in lines:
            h,m,s,k,q,g,y,p,ll,n,steps,ms,old=json.loads(line)
            cell=groups[h,m,k]
            need((s,q) not in cell and n==48 and steps==(12 if k==rk else 48) and s in (13,21,42),'pair or budget')
            need(len(ll)>1 and 0<=y<len(ll) and all(map(math.isfinite,ll)) and ll.index(max(ll))==p,'choice')
            z=sorted(ll)
            cell[s,q]=(g,y,p,z[-1]-z[-2])
    need(len(groups)==8 and sum(map(len,groups.values()))==48408,'factorial design')
    results=[];details=[]
    ref={(r['host'],r['contrast']):r for r in meta['contrasts']}
    for h in ('48','56'):
        for axis in ('solver','weights'):
            pooled=[]
            for fixed in (rk,di):
                a,b=[groups[h,fixed,j] if axis=='solver' else groups[h,j,fixed] for j in (rk,di)]
                need(len(a)==len(b)==6051 and a.keys()==b.keys(),'pairs')
                pairs=[]
                for seed in (13,21,42):
                    trial=[]
                    for (s,q),(g,y,x,margin) in a.items():
                        if s!=seed:continue
                        g1,y1,w,other=b[s,q]
                        need(g==g1 and y==y1,'truth')
                        trial.append((x!=w,int(x==y)-int(w==y),margin,other))
                    need(len(trial)==2017,'seed coverage')
                    pairs.extend(trial)
                    details.append(dict(host=h,axis=axis,fixed=fixed,seed=seed,changes=sum(a[0] for a in trial),
                        rk4_only=sum(a[1]>0 for a in trial),discrete_only=sum(a[1]<0 for a in trial),net=sum(a[1] for a in trial)))
                effect=ref[h,fixed if axis=='solver' else 'train_'+fixed]
                need(abs(sum(t[1] for t in pairs)/6051-effect['delta'])<1e-10,'contrast')
                pooled.extend(pairs)
            changed=sum(t[0] for t in pooled);gains=sum(t[1]>0 for t in pooled);losses=sum(t[1]<0 for t in pooled)
            summary=dict(host=h,axis=axis,n=len(pooled),changes=changed,percent=100*changed/len(pooled),
                         rk4_only=gains,discrete_only=losses,both_wrong_changed=changed-gains-losses)
            for idx,name in ((2,rk),(3,di)):
                for state in (True,False):
                    tag=name+('_changed' if state else '_unchanged')
                    summary[tag]=statistics.median(t[idx] for t in pooled if t[0]==state)
            results.append(summary)
    return dict(summary=results,by_seed=details)

def report(root,write=False):
    result=compute(root)
    for name,rows in result.items():
        f=io.StringIO(newline='')
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
        file=root/('changes-'+name+'.csv')
        if write:file.write_bytes(f.getvalue().encode())
        need(file.read_bytes()==f.getvalue().encode(),file.name)
    if not write:
        parent=json.loads((root.parent/'results.json').read_text())
        need(result==parent['cross_changes'],'exported aggregate differs')
    return result

if __name__=='__main__':
    report(Path(__file__).resolve().parent)
    print('PASS: post hoc changes by solver and by training weights, 24 seed contrasts and four descriptive summaries')
