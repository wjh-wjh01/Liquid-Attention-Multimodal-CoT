"""Recalculate the paired question diagnostics from the archived choices. No model or network required."""
import csv, gzip, json, io, sys, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
def compute(root):
    if not __debug__:raise RuntimeError("Use Python without -O")
    M=['R','D','M','I']
    methods=dict(zip(['rk4','discrete','mcout_multi'],M))
    seeds=[13,21,42]
    steps=[2250,2500,2750,3000]
    def read(name):
        with (root/name).open(encoding='utf-8-sig',newline='') as f:
            yield from csv.DictReader(f)
    test={}; dev={}; selection={}; meta={}
    for r in read('Subgroups/membership.csv'):
        key=(r['split'],r['question_id'])
        assert key not in meta
        meta[key]=r
    def check(part,q,g,y,p):
        r=meta[part,q]
        assert r['image_group']==g and int(r['gold'])==y and 0<=p<int(r['options']) and 0<=y<int(r['options'])
    for r in read('answers.csv'):
        m,s,q=methods[r['method']],int(r['seed']),r['question_id']
        p,y,t=int(r['prediction']),int(r['answer']),int(r['selected_step'])
        check('test',q,r['image_group'],y,p)
        assert (p==y)==int(r['correct']) and (m,s,q) not in test
        assert selection.setdefault((m,s),t)==t
        test[m,s,q]=p
    sources={int(r['seed']):r for r in json.loads((root/'Instant/sources.json').read_bytes())}
    with gzip.open(root/'Instant/scores.jsonl.gz','rt') as f:
        for line in f:
            s,q,g,y,p,ll,a,b,c,e,n,att=json.loads(line)
            check('test',q,g,y,p)
            assert p==np.argmax(ll) and np.isfinite(ll).all() and n==att==48 and ('I',s,q) not in test
            assert test['R',s,q]==a and test['D',s,q]==b
            test['I',s,q]=p
            selection['I',s]=int(sources[s]['selected'])
    for file in ['validation-answers.csv','Comparison/instant-dev.csv']:
        for r in read(file):
            m=methods[r['method']] if 'method' in r else 'I'
            q=r.get('question_id',r.get('id')); s=int(r['seed']); t=int(r['step'])
            p=int(r['prediction']);y=int(r.get('gold',r.get('answer')))
            check('dev',q,r['image_group'],y,p)
            if m=='I':assert int(r['field_calls'])==48
            else:assert (p==y)==int(r['correct'])
            assert (m,s,t,q) not in dev
            dev[m,s,t,q]=int(p==y)
    Q=sorted((q for part,q in meta if part=='test'),key=int)
    V=sorted((q for part,q in meta if part=='dev'),key=int)
    assert len(Q)==2017 and len(test)==len(Q)*12 and len(dev)==len(V)*48 and set(Q).isdisjoint(V)
    assert {p for p,q in meta}=={'dev','test'}
    data={};outputs={}
    def emit(name,header,rows):
        f=io.StringIO();w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split()); w.writerows(rows)
        outputs[name+'.csv']=f.getvalue().encode()
    hits={}; devrows=[]
    for m in M:
        for s in seeds:
            v=[sum(dev[m,s,t,q] for q in V) for t in steps]
            if m=='I':assert v==[sources[s]['dev'][str(t)] for t in steps]
            assert v.index(max(v))==steps.index(selection[m,s]),(m,s,v)
            for t,h in zip(steps,v):
                hits[m,s,t]=h
                devrows.append([m,s,t,h,len(V),int(t==selection[m,s])])
    emit('dev','method seed update correct questions selected',devrows)
    pairs=['RD','RM','RI','DI','MI','DM']
    data['dev_n']=len(V);data['dev']={}
    for t in steps:
        data['dev'][t]={ab:[hits[ab[0],s,t]-hits[ab[1],s,t] for s in seeds] for ab in pairs}
    rows=[];errors=[];flags=[]
    for q in Q:
        r=meta['test',q];y=int(r['gold'])
        ps=[[test[m,s,q] for s in seeds] for m in M]
        c=(np.array(ps)==y).astype(int)
        flags.append(c)
        rows.append([q,r['image_group'],r['train_count'],r['known_stem'],r['skill'],y,*np.ravel(ps),*c.sum(1)])
        for k,m in enumerate(M):
            for j,s in enumerate(seeds):
                if not c[k,j]:
                    errors.append([m,s,selection[m,s],q,r['image_group'],y,ps[k][j]])
    emit('questions','question_id image_group train_count known_stem skill gold '+' '.join(m+str(s) for m in M for s in seeds)+' '+' '.join(m+'_correct' for m in M),rows)
    emit('errors','method seed selected_step question_id image_group gold prediction',errors)
    C=np.asarray(flags)
    data['test']={m:[int(n) for n in C[:,i,:].sum(0)] for i,m in enumerate(M)}
    assert data['test']['I']==[sources[s]['correct'] for s in seeds]
    assert len(errors)==2750 and sum(e[0]!='I' for e in errors)==2024
    prior=sorted((methods[r['method']],int(r['seed']),int(r['selected_step']),r['question_id'],r['image_group'],int(r['answer']),int(r['prediction'])) for r in read('errors.csv'))
    assert prior==sorted(tuple(row) for row in errors if row[0]!='I')
    data['error_ids']=len({e[3] for e in errors})
    seen=np.array([int(r[2])>0 for r in rows]); stem=np.array([int(r[3])>0 for r in rows])
    assert seen.sum()==341 and (seen&~stem).sum()==0 and (~stem).sum()==647
    hist=[];counts=[];strata={'all':np.ones(len(Q),dtype=bool),'match':seen,'nonmatch':~seen,'familiar_stem':~seen&stem,'new_stem':~stem}
    data['strata']={}
    for name,mask in strata.items():
        arr=C[mask]
        groups,idx=np.unique([r[1] for r,ok in zip(rows,mask) if ok],return_inverse=True)
        N=len(arr);G=len(groups)
        details=data['strata'][name]=dict(n=N,groups=G,profiles={},paired={})
        for k,m in enumerate(M):
            histo=np.bincount(arr[:,k,:].sum(1),minlength=4).tolist()
            hist.append([name,N,G,m,*histo,int(arr[:,k,:].sum())])
            details['profiles'][m]=histo
        mat=np.zeros((G,1+2*len(pairs)),dtype=np.int64)
        np.add.at(mat[:,0],idx,1)
        for k,ab in enumerate(pairs):
            a,b=[arr[:,M.index(m),:] for m in ab]
            np.add.at(mat[:,1+2*k],idx,(a-b).sum(1))
            np.add.at(mat[:,2+2*k],idx,a.min(1)-b.min(1))
        rng=np.random.default_rng(728)
        samples=[]
        for start in range(0,10000,96):
            draws=mat[rng.integers(G,size=(min(96,10000-start),G))].sum(1)
            samples.append(100*draws[:,1:]/draws[:,:1])
        sample=np.concatenate(samples);sample[:,0::2]/=3
        bounds=np.quantile(sample,[.025,.975],axis=0)
        if name=='all':
            # Keep the original resampling stream for the two published mean contrasts with Multi.
            rng2=np.random.default_rng(20261222)
            other=[]
            for start in range(0,10000,96):
                draws=mat[rng2.integers(G,size=(min(96,10000-start),G))].sum(1)
                other.append(100*draws[:,1:]/draws[:,:1])
            two=np.quantile(np.concatenate(other),[.025,.975],axis=0)
            for ab in ['RM','DM']:
                k=pairs.index(ab)
                bounds[:,2*k]=two[:,2*k]/3
        for k,ab in enumerate(pairs):
            a,b=[arr[:,M.index(m),:] for m in ab]
            d=(a-b).sum(0).tolist()
            details['paired'][ab]={}
            for j,(endpoint,u,v) in enumerate([('mean',a,b),('all3',a.min(1),b.min(1))]):
                pos=int((u>v).sum());neg=int((u<v).sum())
                nums=[pos,neg,round(100*(pos-neg)/u.size,6),*np.round(bounds[:,2*k+j],6).tolist()]
                details['paired'][ab][endpoint]=nums
                counts.append([name,N,G,ab,endpoint,u.size,*nums,*(d if not j else ['']*3)])
    emit('profiles','stratum questions image_groups method zero one two three correct_responses',hist)
    emit('contrasts','stratum questions image_groups contrast endpoint denominator first_only second_only gap_pp lo_pp hi_pp net13 net21 net42',counts)
    # Jointly resample connected components defined by image identity OR complete text template.
    # As in Table S14b the membership graph is formed before subsetting.
    parent={q:q for q in Q}; representatives={}
    def root_id(q):
        while parent[q]!=q:q=parent[q]
        return q
    for q in sorted(Q):
        for field in ['image_group','template_id']:
            v=meta['test',q][field]
            other=representatives.setdefault((field,v),q)
            lo,hi=sorted((root_id(q),root_id(other)))
            parent[hi]=lo
    links,units=np.unique([root_id(q) for q in Q],return_inverse=True)
    assert len(links)==1587
    linked=[];data['linked']={}
    # Each replicate keeps the full set of seeds and model choices, and samples the same groups across strata.
    for name,mask in strata.items():
        matrix=np.zeros((len(links),13),dtype=np.int64)
        np.add.at(matrix[:,0],units[mask],1)
        for k,ab in enumerate(pairs):
            u,v=[C[mask,M.index(m),:] for m in ab]
            np.add.at(matrix[:,1+2*k],units[mask],(u-v).sum(1))
            np.add.at(matrix[:,2+2*k],units[mask],u.min(1)-v.min(1))
        rng=np.random.default_rng(728);samples=[]
        for _ in range(100):
            draws=matrix[rng.integers(len(links),size=(100,len(links)))].sum(1)
            assert (draws[:,0]>0).all()
            samples.append(100*draws[:,1:]/draws[:,:1])
        sample=np.concatenate(samples);sample[:,0::2]/=3
        bounds=np.quantile(sample,[.025,.975],axis=0)
        data['linked'][name]={}
        for k,ab in enumerate(pairs):
            data['linked'][name][ab]={}
            for j,endpoint in enumerate(['mean','all3']):
                result=data['strata'][name]['paired'][ab][endpoint][:3]+np.round(bounds[:,2*k+j],6).tolist()
                data['linked'][name][ab][endpoint]=result
                linked.append([name,int(mask.sum()),1587,ab,endpoint,*result])
    emit('linked','stratum questions full_components contrast endpoint first_only second_only gap_pp lo_pp hi_pp',linked)
    assert data['linked']['match']['RD']['mean'][3:]==[-.813008,4.964598]
    assert data['linked']['nonmatch']['RD']['mean'][3:]==[-.771889,.736662]
    outputs['summary.json']=(json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode()
    files=['answers.csv','errors.csv','validation-answers.csv','Comparison/instant-dev.csv','Subgroups/membership.csv','Instant/sources.json','Instant/scores.jsonl.gz']
    outputs['inputs.sha256']=''.join(hashlib.sha256((root/name).read_bytes()).hexdigest()+'  '+name+'\n' for name in files).encode()
    return outputs
if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--build':
        root=Path(sys.argv[2]);target=Path(sys.argv[3]);target.mkdir(exist_ok=True)
        for name,blob in compute(root).items():(target/name).write_bytes(blob)
    else:
        assert len(sys.argv)==1
        target=Path(__file__).resolve().parent
        for name,blob in compute(target.parent).items():
            if (target/name).read_bytes()!=blob:raise ValueError('Discrepancy in '+name)
        print('Verified 12 fits, 48 validation screens, 24,204 test choices, 2,750 errors and all paired diagnostics.')
