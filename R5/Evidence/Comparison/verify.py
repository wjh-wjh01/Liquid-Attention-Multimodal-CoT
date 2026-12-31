"""Post hoc skill checks for the paired instantaneous-attention control. CPU only."""
from pathlib import Path
import csv,gzip,hashlib,json,math,io
import numpy as np
SEEDS=(13,21,42)
STEPS=(2250,2500,2750,3000)
FOCUS={'objects':'Compare properties of objects','solutions':'Compare concentrations of solutions',
       'question':'Identify the experimental question','planets':'Analyze data to compare properties of planets'}
BASE=('rk4','discrete','instant')
PAIRS={'RI':('rk4','instant'),'DI':('discrete','instant'),'RD':('rk4','discrete'),
       'device_RI':('same_rk4','instant'),'device_DI':('same_discrete','instant')}
SCOPES=('all','two','other',*FOCUS,'unseen_stem','unmatched')
PIN='e8c0c03f960065bad22e410dfe787de1d3ca6bb0986baf42eda3887484934c33'
ARCHIVE13='4a5cb95f2f05c76e94bd7ea4ee90e0e6d9628e3d6be09116e1e28cb73ce36aa7'
def need(ok,why):
    if not ok:raise ValueError('Comparison skills: '+str(why))
def get(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def serialize(rows):
    out=io.StringIO(newline='');w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows);return out.getvalue().encode('utf-8-sig')
def mapping(d):
    p=d/'Subgroups/membership.csv';need(sha(p)==PIN,'skill and template map')
    data={'dev':{},'test':{}}
    for x in read(p):
        t=data[x['split']];q=x['question_id']
        need(q not in t and 0<=int(x['gold'])<int(x['options']),'membership')
        t[q]=x
    need(len(data['dev'])==1719 and len(data['test'])==2017 and len({x['skill'] for x in data['test'].values()})==115,'splits')
    return data
def ref(d,split,meta,seeds):
    arms={(s,t,m):{} for s in seeds for t in (STEPS if split=='dev' else [0]) for m in BASE[:2]}
    for r in read(d/('validation-answers.csv' if split=='dev' else 'answers.csv')):
        m=r['method'];s=int(r['seed'])
        if m not in BASE[:2] or s not in seeds:continue
        t=int(r['step']) if split=='dev' else 0
        q=r['question_id'];b=meta[q];a=arms[s,t,m];z=int(r['prediction'])
        need(q not in a and int(r.get('field_calls',48))==48 and (r['image_group'],r['answer'])==(b['image_group'],b['gold']) and
             0<=z<int(b['options']) and int(r['correct'])==int(z==int(b['gold'])),'reference '+q)
        a[q]=z
    need(all(a.keys()==meta.keys() for a in arms.values()),'incomplete references')
    return arms
def dev_projection(raw,s,receipt):
    rows=[]
    for t in STEPS:
        buf=raw.read('train/dev-%06d.jsonl'%t);seen=set();n=0
        for ln in buf.splitlines():
            r=json.loads(ln);ll=r['choice_log_likelihoods'];q=r['id'];p=r['prediction']
            need(q not in seen and r['seed']==s and r['method']=='instant' and r['checkpoint']=='step-%06d'%t and
                 r['nfe']==r['temperature_calls']==r['instant_scores']==48 and r['steps']==12 and all(map(math.isfinite,ll)) and
                 p==ll.index(max(ll)) and r['correct']==(p==r['answer']),'raw validation')
            n+=int(r['correct']);seen.add(q)
            rows.append(dict(seed=s,step=t,id=q,image_group=r['group'],gold=r['answer'],options=len(ll),prediction=p,field_calls=48))
        need(len(seen)==1719 and n==receipt['dev'][str(t)],'validation receipt')
    return rows
def scopes(meta,all_skills=False):
    groups={'all':list(meta)}
    for k,skill in FOCUS.items():groups[k]=[q for q,x in meta.items() if x['skill']==skill]
    both=set(groups['objects']+groups['solutions'])
    groups.update(two=[q for q in meta if q in both],other=[q for q in meta if q not in both],
                  unmatched=[q for q,x in meta.items() if int(x['train_count'])==0],
                  unseen_stem=[q for q,x in meta.items() if int(x['known_stem'])==0])
    if all_skills:
        for skill in sorted({x['skill'] for x in meta.values()}):
            groups['skill/'+skill]=[q for q,x in meta.items() if x['skill']==skill]
    return groups
def paired(split,meta,arms,seeds):
    groups=scopes(meta,split=='test');out=[];vectors={}
    for label,ids in groups.items():
        n=len(ids);need(n>0,'empty subset '+label)
        images=[meta[q]['image_group'] for q in ids]
        if split=='test' and label in SCOPES:vectors[label]=(images,{})
        gold=np.array([int(meta[q]['gold']) for q in ids])
        common=dict(scope=label,n=n,images=len(set(images)),template_matches=sum(int(meta[q]['train_count'])>0 for q in ids),
                    familiar_stems=sum(int(meta[q]['known_stem']) for q in ids))
        for s in seeds:
            for t in (STEPS if split=='dev' else [0]):
                keys=BASE if split=='dev' else (*BASE,'same_rk4','same_discrete')
                pred={k:np.array([arms[s,t,k][q] for q in ids]) for k in keys}
                hit={k:(p==gold).astype(int) for k,p in pred.items()}
                row=dict(**common,seed=s,step=t if t else 'selected',**{k:int(a.sum()) for k,a in hit.items()})
                for name,(a,b) in PAIRS.items():
                    if a not in keys:continue
                    diff=hit[a]-hit[b]
                    row[name]=int(diff.sum());row[name+'_gains']=int((diff>0).sum());row[name+'_losses']=int((diff<0).sum())
                    row[name+'_flips']=int((pred[a]!=pred[b]).sum())
                    if label in vectors:vectors[label][1].setdefault(name,[]).append(diff)
                row['persistent_only']=int((hit['rk4']*hit['discrete']*(1-hit['instant'])).sum())
                row['instant_only']=int(((1-hit['rk4'])*(1-hit['discrete'])*hit['instant']).sum())
                out.append(row)
    return out,vectors
def direction(net):
    if all(x>0 for x in net):return 'positive'
    if all(x<0 for x in net):return 'negative'
    if all(x==0 for x in net):return 'tied'
    return 'mixed_or_tied'
def intervals(images,vec):
    labs,idx=np.unique(images,return_inverse=True);g=len(labs)
    mat=np.zeros((g,len(vec)+1));np.add.at(mat,idx,np.column_stack([np.ones(len(images)),*vec]))
    rng=np.random.default_rng(728);draws=[]
    for n in range(0,10000,96):
        u=mat[rng.integers(0,g,(min(96,10000-n),g))].sum(1)
        draws.append(u[:,1:]/u[:,:1])
    return np.quantile(np.vstack(draws),[.025,.975],axis=0).T*100
def pool(vectors):
    results={}
    for label in SCOPES:
        images,z=vectors[label];need(all(len(z[k])==3 for k in PAIRS),'all three seed pairs required')
        means=[np.mean(z[k],axis=0) for k in PAIRS];new=[np.mean(z[k][1:],axis=0) for k in PAIRS]
        ci=intervals(images,means+new);results[label]={}
        for j,k in enumerate(PAIRS):
            net=[int(x.sum()) for x in z[k]]
            results[label][k]=dict(net=net,n=len(images),groups=len(set(images)),direction=direction(net),
                pp=float(means[j].mean()*100),low=float(ci[j,0]),high=float(ci[j,1]),
                followup_pp=float(new[j].mean()*100),followup_low=float(ci[j+len(PAIRS),0]),
                followup_high=float(ci[j+len(PAIRS),1]),followup_direction=direction(net[1:]),
                omit_one_pp=[100*(sum(net)-x)/(2*len(images)) for x in net])
    return results
def load_test(d,meta,seeds):
    a=ref(d,'test',meta,seeds)
    for s in seeds:
        for k in ('instant','same_rk4','same_discrete'):a[s,0,k]={}
    with gzip.open(d/'Instant/scores.jsonl.gz','rt')as f:
        for line in f:
            s,q,g,y,p,ll,r,b,c,e,n,att=json.loads(line);x=meta[q]
            need(s in seeds and q not in a[s,0,'instant'] and n==att==48 and
                (g,y,len(ll))==(x['image_group'],int(x['gold']),int(x['options'])) and
                r==a[s,0,'rk4'][q] and b==a[s,0,'discrete'][q] and p==ll.index(max(ll)) and
                all(0<=z<len(ll) for z in [p,c,e]),'test pairing')
            for k,z in zip(('instant','same_rk4','same_discrete'),(p,c,e)):a[s,0,k][q]=z
    need(all(x.keys()==meta.keys() for x in a.values()),'missing test items')
    return a
def load_dev(d,meta,seeds,receipts):
    a=ref(d,'dev',meta,seeds)
    for s in seeds:
        for t in STEPS:a[s,t,'instant']={}
    for r in read(d/'Comparison/instant-dev.csv'):
        s,t=int(r['seed']),int(r['step']);q=r['id'];b=meta[q];p=int(r['prediction']);z=a[s,t,'instant']
        need(q not in z and r['field_calls']=='48' and 0<=p<int(b['options']) and
            (r['image_group'],r['gold'],r['options'])==(b['image_group'],b['gold'],b['options']),'validation pairing')
        z[q]=p
    need(all(x.keys()==meta.keys() for x in a.values()),'missing validation items')
    for s in seeds:
        counts={str(t):sum(p==int(meta[q]['gold'])for q,p in a[s,t,'instant'].items()) for t in STEPS}
        need(counts==receipts[s]['dev'] and max(STEPS,key=lambda t:counts[str(t)])==receipts[s]['selected'],'validation scores and selection')
    return a
def crosscheck(test,dev,receipts,seeds):
    need(all(r['n']==58 for r in dev if r['scope']=='solutions'),'validation scope')
    rows={(r['seed'],r['scope']):r for r in test}
    for s in seeds:
        full=rows[s,'all'];pair=rows[s,'two'];other=rows[s,'other']
        need((full['n'],full['images'],pair['n'],other['n'],pair['template_matches'],pair['familiar_stems'])==(2017,1799,129,1888,50,129),'scope sizes')
        need(full['instant']==receipts[s]['correct'],'instantaneous correct')
        for k in [*BASE,*PAIRS]:
            need(full[k]==pair[k]+other[k]==sum(r[k] for r in test if r['seed']==s and r['scope'].startswith('skill/')),'partition '+k)
    if 13 in seeds:
        need(receipts[13]['archive']==ARCHIVE13,'discovery source')
        for key,expected in {'all':(1793,1794,1774),'objects':(62,55,48),'solutions':(36,34,24),'question':(56,55,49),'planets':(23,20,18),'other':(1695,1705,1702)}.items():
            need(tuple(rows[13,key][k] for k in BASE)==expected,'discovery audit '+key)
        need([r['RI'] for r in dev if r['scope']=='solutions' and r['seed']==13]==[15,12,11,8],'validation discovery')
TRANSITION='829d42a385299f788723100a97feeec85295e698d48ef89fde95369ccd1f3009'
def verify_handoff(raw,receipt):
    data=raw.read('handoff23/transition.json');v=json.loads(data)
    need(hashlib.sha256(data).hexdigest()==receipt['transition']==TRANSITION,'fixed migration record')
    need(receipt['host']=='48' and receipt['test_host']=='23' and receipt['resume_step']==1578 and receipt['protocol']==v['protocol'],'source and target')
    meta=json.loads(raw.read('train/step-001578/checkpoint.json'))
    need(meta['step']==1578 and meta['weights']==v['model_sha256'] and meta['optimizer']==v['adam_sha256'],'migrated checkpoint')
    updates=raw.read('train/updates.jsonl').splitlines(keepends=True)
    need(len(updates)==3000 and hashlib.sha256(b''.join(updates[:1578])).hexdigest()==v['updates_prefix_sha256'],'original ordered updates')
    for n,line in enumerate(updates,1):
        q=json.loads(line);attempt=Path(q['attempt'])
        need(q['step']==n and q['probe']['adam_step']==n and attempt.name.isdigit(),'step order')
        if n>1578:
            need(hashlib.sha256(str(attempt.parent).encode()).hexdigest()=='de09c9ea0739e8a6cd4518c11b66e23d4e00bada5b7f513ce6792d815bc7b2a6','continuation path')
        else:need(hashlib.sha256(str(attempt.parent).encode()).hexdigest()=='32f81a3210a4f20119ed6e36a52a2cbc79e246de3c6e3bdc8f4e0f07b47ee9d9','original path')
    need(json.loads(raw.read('tested.json'))['host']=='23','test host')
    return v
def compute(d):
    need(sha(d/'Instant/handoff23.json')==TRANSITION,'handoff evidence')
    source=get(d/'Instant/sources.json');need([a['seed'] for a in source]==list(SEEDS),'missing, repeated or reordered fit')
    receipts={r['seed']:r for r in source}
    m=mapping(d)
    test,v=paired('test',m['test'],load_test(d,m['test'],SEEDS),SEEDS)
    dev,_=paired('dev',m['dev'],load_dev(d,m['dev'],SEEDS,receipts),SEEDS)
    crosscheck(test,dev,receipts,SEEDS)
    z=pool(v);old=get(d/'Instant/results.json')
    for k,method in [('RI','rk4'),('DI','discrete'),('device_RI','same_rk4'),('device_DI','same_discrete')]:
        a=z['all'][k];b=next(y for y in old['contrasts'] if y['name']==method)
        need(a['net']==[r['net'] for r in old['paired'] if r['name']==method] and
             all(abs(a[x]-100*b[y])<1e-8 for x,y in [('pp','delta'),('low','low'),('high','high')]),'S14p agreement '+k)
    details={};wide=[]
    for name in [k for k in scopes(m['test'],True) if k.startswith('skill/')]:
        for k in ('RI','DI','RD'):
            net=[r[k]for r in test if r['scope']==name]
            wide.append(dict(skill=name[6:],contrast=k,n=next(r['n']for r in test if r['scope']==name),seed13=net[0],seed21=net[1],seed42=net[2],direction=direction(net),followup_direction=direction(net[1:])))
    for k in ('RI','DI','RD'):
        details[k]={tag:sum(y['contrast']==k and y['direction']==tag for y in wide) for tag in ('positive','negative','tied','mixed_or_tied')}
    val={name:{k:[[r[k] for r in dev if r['scope']==name and r['seed']==s]for s in SEEDS]for k in ('RI','DI')} for name in FOCUS}
    paths=['Subgroups/membership.csv','answers.csv','validation-answers.csv','Instant/sources.json','Instant/scores.jsonl.gz','Instant/results.json','Instant/handoff23.json','Comparison/instant-dev.csv']
    obj=dict(seeds=list(SEEDS),draws=10000,resampling_seed=728,discovery_seed=13,focus=FOCUS,scopes=z,skills=details,validation=val,
             inputs={p:sha(d/p) for p in paths})
    return obj,{'test.csv':test,'validation.csv':dev,'skills.csv':wide}
def check(d,export=False):
    root=d/'Comparison';summary,tables=compute(d)
    for name,rows in tables.items():
        path=root/name;buf=serialize(rows)
        if export:path.write_bytes(buf)
        need(path.read_bytes()==buf,name)
    path=root/'summary.json'
    if export:path.write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    def check_summary(x,y):
        if isinstance(x,dict):
            need(x.keys()==y.keys(),'summary fields')
            for k in x:check_summary(x[k],y[k])
        elif isinstance(x,list):
            for a,b in zip(x,y,strict=True):check_summary(a,b)
        elif isinstance(x,float):need(math.isfinite(x) and abs(x-y)<1e-10,'summary values')
        else:need(x==y,'summary mismatch')
    check_summary(summary,get(path))
    if not export:
        data=get(d/'results.json')
        check_summary(summary,data['comparison'])
        need(get(d/'Instant/handoff23.json')==data['instant']['handoff23'],'migration agreement')
    return summary
if __name__=='__main__':
    base=Path(__file__).resolve().parent.parent
    check(base)
    print('Verified comparison skills, all 115 skills, 3 seeds, 6051 test and 20628 validation decisions per method.')
