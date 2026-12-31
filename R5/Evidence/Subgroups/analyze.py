"""Post hoc comparisons. Uses only the sealed prediction tables and the frozen item map."""
from pathlib import Path
import collections,csv,hashlib,io,itertools,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
SEEDS=(13,21,42)
GRID=(2250,2500,2750,3000)
METHODS=('rk4','discrete','mcout_multi')
MAP='e8c0c03f960065bad22e410dfe787de1d3ca6bb0986baf42eda3887484934c33'
FOCUS=('Compare magnitudes of magnetic forces','Diffusion across membranes')
def need(b,m):
    if not b:raise ValueError(m)
def read(p):
    with p.open(encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(rows):
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows);return buf.getvalue().encode('utf-8-sig')
def components(items):
    roots={};images={};templates={}
    def root(i):
        while i in roots:i=roots[i]
        return i
    for r in items:
        i=r['question_id']
        for graph,key in [(images,'image_group'),(templates,'template_id')]:
            lo,hi=sorted([root(i),root(graph.setdefault(r[key],i))])
            if lo!=hi:roots[hi]=lo
    names,idx=np.unique([root(x['question_id'])for x in items],return_inverse=True)
    return len(names),idx.reshape(-1)
def boot(mat,fn):
    g=len(mat);rng=np.random.default_rng(728)
    draws=[]
    for _ in range(100):
        picks=rng.integers(g,size=(100,g));draws.append(fn(mat[picks].sum(1)))
    y=np.concatenate(draws);need(len(y)==10000 and np.isfinite(y).all(),'missing bootstrap replicate')
    return np.column_stack([fn(mat.sum(0)),np.percentile(y,[2.5,97.5],axis=0).T])
def group_masks(a):
    match=np.array([int(x['train_count'])>0 for x in a]);pairs={}
    shared=set.intersection(*[{r['skill'] for r,v in zip(a,match) if v==k} for k in [True,False]])
    def add(name,mask):
        if mask.any():
            need(name not in pairs,'duplicate group');pairs[name]=np.flatnonzero(mask)
    for prefix,mask in [('matched',match),('unmatched',~match)]:
        add(prefix,mask)
        common=np.array([r['skill'] in shared for r in a])
        add(prefix+'/shared',mask&common);add(prefix+'/exclusive',mask&~common)
        for field in ['subject','topic','skill','options','known_stem','known_skill']:
            for label in sorted({r[field] for r in a}):
                flag=np.array([r[field]==label for r in a])
                add(prefix+'/'+field+'/'+label,mask&flag)
                if field=='skill' and (mask&flag).any():add(prefix+'/omit/'+label,mask&~flag)
    add('matched/other_skills',match&np.array([r['skill'] not in FOCUS for r in a]))
    for status in ['same','different','tie']:
        add('matched/mode/'+status,match&np.array([('tie' if not r['train_mode'] else 'same' if r['gold']==r['train_mode'] else 'different')==status for r in a]))
    add('matched/unique_mode',match&np.array([bool(r['train_mode']) for r in a]))
    return pairs,match,len(shared)
def metrics(v):
    need(v.ndim==2 and v.shape[1]==3 and len(v)>0,'matrix')
    return dict(trials=int(v.size),correct=int(v.sum()),pct=100*int(v.sum())/v.size,**{f'correct_{s}':int(x)for s,x in zip(SEEDS,v.sum(0))})
def gap(a,b):
    diff=a-b
    return dict(trials=int(a.size),left_only=int((diff==1).sum()),right_only=int((diff==-1).sum()),net=int(diff.sum()),gap_pp=100*int(diff.sum())/a.size,**{f'net_{s}':int(x) for s,x in zip(SEEDS,diff.sum(0))})
def evaluate(folder,write=False):
    e=folder.parent;f=folder/'membership.csv'
    need(digest(f)==MAP,'frozen membership changed')
    items=read(f);meta={r['question_id']:r for r in items}
    need(len(meta)==len(items)==3736,'membership coverage')
    training=e/'Training'
    split=read(training/'splits.csv');counts=collections.Counter(r['template_id'] for r in split if r['split']=='train')
    static_pairs=read(training/'switch-design.csv')
    design={r[z]:r['pair']for r in static_pairs for z in ('a','b')}
    need(len(static_pairs)==93 and len(design)==186,'static pair design')
    for r in split:
        if r['split']=='train':continue
        a=meta[r['question_id']]
        need(all(a[k]==v for k,v in r.items()) and int(a['train_count'])==counts[a['template_id']] and a['static_pair']==design.get(r['question_id'],''),'split, template or pair mismatch')
    details=read(e/'by-seed.csv')
    need(len(details) in (6,9),'incomplete stage')
    methods=METHODS[:len(details)//3];contrasts=list(itertools.combinations(methods,2))
    selected={(r['method'],int(r['seed'])):int(r['selected_step'])for r in details}
    need(set(selected)==set(itertools.product(methods,SEEDS)) and set(selected.values())<=set(GRID),'seed selection')
    panels=collections.defaultdict(dict)
    for role,file,field in [('test','answers.csv','selected_step'),('dev','validation-answers.csv','step')]:
        for r in read(e/file):
            i=r['question_id'];x=meta[i];m=r['method'];s=int(r['seed']);k=int(r[field]);p=int(r['prediction'])
            need((m,s) in selected and (k==selected[m,s] if role=='test' else k in GRID),'method, seed or step')
            need(x['split']==role and r['image_group']==x['image_group'] and r['answer']==x['gold'] and 0<=p<int(x['options']) and int(r['correct'])==int(p==int(x['gold'])),'prediction identity')
            block=panels[role,m,s,k];need(i not in block,'repeated prediction');block[i]=p
    need(len(panels)==15*len(methods),'missing checkpoints')
    dev=read(e/'validation.csv')
    need(len(dev)==len(methods)*12,'validation coverage')
    need({(r['method'],int(r['seed']),int(r['step']))for r in dev}==set(itertools.product(methods,SEEDS,GRID)),'validation grid identity')
    for key,step in selected.items():
        eligible=sorted((int(r['step']),int(r['correct']))for r in dev if (r['method'],int(r['seed']))==key)
        need(step==max(eligible,key=lambda pair:pair[1])[0],'selected checkpoint drift')
    for r in dev:
        m,s,k=r['method'],int(r['seed']),int(r['step'])
        z=panels['dev',m,s,k]
        need(len(z)==1719 and sum(p==int(meta[i]['gold'])for i,p in z.items())==int(r['correct']) and (r['selected']=='1')==(selected[m,s]==k),'validation totals')
    for key,ids in panels.items():need(len(ids)==(2017 if key[0]=='test' else 1719),'missing items')
    result={'methods':list(methods),'membership_sha256':MAP,'splits':{},'resampling_seed':728,'draws':10000}
    skill_panels={}
    records=[];deltas=[];intervals=[];grid=[];per_template=[]
    for role in ['test','dev']:
        a=sorted([r for r in items if r['split']==role],key=lambda r:r['question_id'])
        y=np.array([int(t['gold'])for t in a])[:,None]
        def pred(m,step=None):
            return np.array([[panels[role,m,s,step or selected[m,s]][r['question_id']] for s in SEEDS]for r in a])
        p={m:pred(m) for m in methods}
        v={m:(p[m]==y).astype(int) for m in methods}
        if role=='test':
            for row in details:need(int(v[row['method']][:,SEEDS.index(int(row['seed']))].sum())==int(row['correct']),'test totals')
        masks,matched,shared=group_masks(a)
        n,idx=components(a)
        skill_panels[role]=(a,p,v,idx)
        need((len(a),int(matched.sum()),shared,n)==((2017,341,13,1587) if role=='test' else (1719,387,12,1404)),'frozen strata')
        result['splits'][role]=dict(questions=len(a),templates=len({r['template_id'] for r in a}),components=n,shared_skills=shared,groups=len(masks))
        def add(name,unit,z):
            for m in methods:records.append(dict(split=role,group=name,unit=unit,method=m,**metrics(z[m])))
            for u,w in contrasts:deltas.append(dict(split=role,group=name,unit=unit,left=u,right=w,**gap(z[u],z[w])))
        for name,ids in masks.items():add(name,'question',{m:v[m][ids] for m in methods})
        mod=masks['matched/unique_mode'];mode=np.array([int(a[j]['train_mode']) for j in mod])[:,None]
        add('modal_prediction','agreement',{m:(p[m][mod]==mode).astype(int) for m in methods})
        for t in sorted({r['template_id']for r in a}):
            ix=[i for i,r in enumerate(a)if r['template_id']==t]
            for m in methods:per_template.append(dict(split=role,template_id=t,matched=int(matched[ix[0]]),method=m,**metrics(v[m][ix])))
        if role=='dev':
            for step in GRID:
                correct={m:(pred(m,step)==y).astype(int)for m in methods}
                for tag in ['matched','unmatched']:
                    for m in methods:grid.append(dict(step=step,group=tag,method=m,**metrics(correct[m][masks[tag]])))
        def store(tag,u,w,size,vals):
            point,l,h=map(float,vals)
            intervals.append(dict(split=role,group=tag,left=u,right=w,clusters=size,gap_pp=point,lo_pp=l,hi_pp=h,valid_draws=10000))
        for u,w in contrasts:
            delta=(v[u]-v[w]).sum(1)
            matrix=np.zeros((n,4))
            for j,flag in enumerate([matched,~matched]):
                np.add.at(matrix[:,2*j],idx[flag],delta[flag]);np.add.at(matrix[:,2*j+1],idx[flag],3)
            def effects(z):
                l=z[...,0]/z[...,1];r=z[...,2]/z[...,3]
                return 100*np.stack((l,r,l-r,(z[...,0]+z[...,2])/(z[...,1]+z[...,3])),axis=-1)
            for tag,vals in zip(('matched','unmatched','interaction','overall_linked'),boot(matrix,effects)):store(tag,u,w,n,vals)
        if role=='test':
            ix={r['question_id']:j for j,r in enumerate(a)}
            for flag in [True,False]:
                pairs=[(ix[r['a']],ix[r['b']]) for r in static_pairs if matched[ix[r['a']]]==flag]
                need(all(a[i]['template_id']==a[j]['template_id'] and y[i,0]!=y[j,0] and a[i]['image_group']!=a[j]['image_group'] for i,j in pairs),'static controls')
                names,gidx=np.unique([a[i]['template_id']for i,j in pairs],return_inverse=True)
                need((len(pairs),len(names))==((86,50) if flag else (7,7)),'static subset')
                zz={m:np.stack([v[m][i]*v[m][j] for i,j in pairs])for m in methods}
                tag='both_matched' if flag else 'both_unmatched'
                add(tag,'pair',zz)
                if flag:
                    for u,w in contrasts:
                        mat=np.zeros((len(names),2));np.add.at(mat[:,0],gidx.reshape(-1),(zz[u]-zz[w]).sum(1));np.add.at(mat[:,1],gidx.reshape(-1),3)
                        store(tag,u,w,len(names),boot(mat,lambda z:(100*z[...,0]/z[...,1])[...,None])[0])
    # Pin the two completed arms. Additional methods always use the same question map.
    def lookup(rows,**fields):
        r=[x for x in rows if all(x[k]==v for k,v in fields.items())]
        need(len(r)==1,'nonunique result');return r[0]
    fixed=dict(left='rk4',right='discrete',split='test')
    for name,vals in [('matched',(2.15,-.81,4.96)),('unmatched',(-.04,-.77,.74)),('interaction',(2.19,-.88,5.10)),('overall_linked',(.33,-.46,1.13)),('both_matched',(3.88,-1.69,9.36))]:
        r=lookup(intervals,group=name,**fixed)
        need(tuple(round(r[k],2) for k in ('gap_pp','lo_pp','hi_pp'))==vals,'six-fit interval drift')
    for name,net in [('matched',22),('unmatched',-2),('matched/shared',2),('unmatched/shared',4),('matched/other_skills',3),('matched/mode/different',13),('matched/skill/'+FOCUS[0],13),('matched/skill/'+FOCUS[1],6),('unmatched/known_stem/0',-2),('unmatched/known_stem/1',0),('unmatched/known_skill/0',2),('both_matched',10)]:
        need(lookup(deltas,group=name,**fixed)['net']==net,'diagnostic drift '+name)
    for name,expected in [('matched',(90,68,2,7,13)),('unmatched',(139,141,-3,-5,6)),('matched/skill/'+FOCUS[0],(6,8,-1)),('matched/skill/'+FOCUS[1],(-3,2,7))]:
        r=lookup(deltas,group=name,**fixed)
        need(tuple(r[k]for k in ('net_13','net_21','net_42'))==expected[-3:],'seed counts')
        if name in ('matched','unmatched'):need((r['left_only'],r['right_only'])==expected[:2],'discordant counts')
    for name,a,b in [('modal_prediction',484,488),('matched/mode/different',399,386),('unmatched/known_stem/1',2825,2825),('unmatched/known_stem/0',1685,1687),('unmatched/known_skill/0',400,398),('both_matched',185,175)]:
        need([lookup(records,split='test',group=name,method=m)['correct']for m in METHODS[:2]]==[a,b],'diagnostic counts')
    for g,expected in [('matched',36),('unmatched',-14)]:
        need(lookup(deltas,split='dev',group=g,left='rk4',right='discrete')['net']==expected,'selected dev totals')
        for step in GRID:
            l,r=[lookup(grid,step=step,group=g,method=m)['correct']for m in METHODS[:2]]
            need(l>r if g=='matched' else l<r,'common step pattern')
    sets=[{r['template_id']for r in items if r['split']==role and int(r['train_count'])}for role in ('test','dev')]
    need(len(sets[0])==150 and len(sets[0]&sets[1])==87,'shared templates')
    for r in intervals:
        if r['group'] in ['matched','unmatched','both_matched']:
            item=lookup(deltas,**{k:r[k] for k in ('split','group','left','right')})
            need(abs(r['gap_pp']-item['gap_pp'])<1e-9,'interval point')
    result.update(intervals=intervals,table=[r for r in records if r['split']=='test' and r['group'] in ('matched','unmatched','matched/shared','unmatched/shared','matched/other_skills','matched/skill/'+FOCUS[0],'matched/skill/'+FOCUS[1],'unmatched/known_stem/0','unmatched/known_skill/0','matched/mode/different','both_matched','modal_prediction')])
    tables={'groups.csv':records,'paired.csv':deltas,'intervals.csv':intervals,'validation-grid.csv':grid,'per-template.csv':per_template}
    if __package__:
        from . import skills as module, size_audit as support, weight_audit as weights, stability_audit as stability
    else:
        from importlib.util import spec_from_file_location,module_from_spec
        spec=spec_from_file_location('skill_audit',HERE/'skills.py')
        module=module_from_spec(spec);spec.loader.exec_module(module)
        spec=spec_from_file_location('size_audit',HERE/'size_audit.py')
        support=module_from_spec(spec);spec.loader.exec_module(support)
        spec=spec_from_file_location('weight_audit',HERE/'weight_audit.py')
        weights=module_from_spec(spec);spec.loader.exec_module(weights)
        spec=spec_from_file_location('stability_audit',HERE/'stability_audit.py')
        stability=module_from_spec(spec);spec.loader.exec_module(stability)
    result['skill_audit'],extra=module.run(skill_panels,methods)
    result['size_audit'],more=support.run(skill_panels['test'],methods,module,boot,extra)
    result['weight_audit'],weights_csv=weights.run(skill_panels['test'],methods,module,result['size_audit'],extra)
    result['stability_audit'],stable_csv=stability.run(skill_panels['test'],methods,module,boot,extra,result['weight_audit'])
    tables.update(stable_csv)
    tables.update(weights_csv)
    tables.update(more)
    tables.update(extra)
    for name,rs in tables.items():
        dest=folder/name;blob=dump(rs)
        if write:dest.write_bytes(blob)
        else:
            original=read(dest);need(len(original)==len(rs),name)
            for x,r in zip(original,rs):
                need(set(x)==set(r) and all(abs(float(x[k])-v)<1e-8 if isinstance(v,float) else x[k]==str(v) for k,v in r.items()),'recomputed table mismatch '+name)
    return result
if __name__=='__main__':
    got=evaluate(HERE)
    info=json.loads((HERE.parent/'results.json').read_bytes())['subgroups']
    need(info['methods']==got['methods'] and info['splits']==got['splits'] and info['membership_sha256']==MAP,'report mismatch')
    need(info['skill_audit']==got['skill_audit'],'skill summary drift')
    print('Verified 115 official test skills, 99 validation skills, pairwise seed counts, exact sign flips and Holm families.',got['skill_audit']['total_tests'],'test contrasts.')
    for k in ('summary','seeds'):
        for a,b in zip(info['stability_audit'][k],got['stability_audit'][k],strict=True):
            need(a.keys()==b.keys() and all(abs(a[f]-v)<1e-9 if isinstance(v,float) else a[f]==v for f,v in b.items()),'stability summary '+k)
    print('Verified paired stability on 87 and 85 skills, unchanged IDs, seed contrasts and clustered intervals.',len(got['stability_audit']['summary'])//2,'method pair(s).')
    need(info['weight_audit']==got['weight_audit'],'weighting summary drift')
    print('Verified full-test weighting contributions for all 115 skills, 28 singleton IDs, three size bands and three seeds.',len(got['weight_audit']['summary']),'method pair(s).')
    need(info['size_audit'].keys()==got['size_audit'].keys(),'size summary keys')
    for key,rs in got['size_audit'].items():
        for a,b in zip(info['size_audit'][key],rs,strict=True):
            need(a.keys()==b.keys() and all(abs(a[f]-v)<1e-8 if isinstance(v,float) else a[f]==v for f,v in b.items()),'size summary '+key)
    print('Verified post hoc 46-skill subset, 1790 questions, eight cutoffs, both weighting schemes and paired intervals.',len(got['size_audit']['grid'])//8,'method pair(s).')
    for k in ('intervals','table'):
        need(len(info[k])==len(got[k]),k)
        for a,b in zip(info[k],got[k]):
            need(a.keys()==b.keys() and all(abs(a[f]-v)<1e-8 if isinstance(v,float) else a[f]==v for f,v in b.items()),'report cells')
    print('Verified frozen template and skill groups, selected predictions, four validation panels per fit, all paired contrasts and static controls.',got['methods'],got['splits'])
