"""Reconstruct the exploratory analyses from paired choice files. Offline, CPU only."""
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path as P
import csv, json, io, hashlib, sys, math
import numpy as np
if not __debug__: raise RuntimeError('Run without -O')
SEEDS=(13,21,42)
FOUR=('Compare magnitudes of magnetic forces','Identify the Thirteen Colonies',
      'Identify and select countries of the Caribbean','Compare concentrations of solutions')
LABELS=('Magnetic force magnitude','Thirteen Colonies','Caribbean countries','Solution concentration')
Z42='db3cbfbb5a748ccfcb60b4e376ae578f8034327c6ee58959192385b21802d51b'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as t:return list(csv.DictReader(t))
def read(f):return json.loads(f.read_bytes())
def by(items,key):
    groups=defaultdict(list)
    for r in items:groups[r[key]].append(r)
    return groups
def direction(v):
    if min(v)>0:return 'carry_all'
    if max(v)<0:return 'reset_all'
    if min(v)==max(v)==0:return 'all_tied'
    if min(v)==0:return 'carry_and_ties'
    if max(v)==0:return 'reset_and_ties'
    return 'mixed'
def signflip(values):
    pmf=Counter({0:1})
    for v in values:
        if not v: continue
        nxt=Counter()
        for k,count in pmf.items():
            nxt[k+v]+=count
            nxt[k-v]+=count
        pmf=nxt
    lim=abs(sum(values))
    return Fraction(sum(m for k,m in pmf.items() if abs(k)>=lim),sum(pmf.values()))
def interval(v,key,dim):
    blocks=by(v,key)
    mat=np.array([(sum(sum(r['delta']) for r in blocks[k]),len(blocks[k])*dim) for k in sorted(blocks)],dtype=np.int64)
    rng=np.random.default_rng(728);a=[]
    for _ in range(100):
        b=mat[rng.integers(len(mat),size=(100,len(mat)))].sum(axis=1)
        a.extend(100*b[:,0]/b[:,1])
    return np.percentile(a,[2.5,97.5]).round(7).tolist()
def measure(items,seeds):
    n=len(items);assert n>0
    def per(j):
        co=sum(r['C'][j] for r in items);ro=sum(r['R'][j] for r in items)
        win=sum(r['delta'][j]>0 for r in items);loss=sum(r['delta'][j]<0 for r in items)
        changed=sum(r['cp'][j]!=r['rp'][j] for r in items)
        assert win-loss==co-ro and win+loss<=changed<=n
        return dict(carry=co,reset=ro,win=win,loss=loss,net=win-loss,changed=changed)
    parts=[per(j) for j in range(len(seeds))]
    vec=[p['net'] for p in parts]
    result=dict(n=n,seed_counts=parts,net=vec,pp=round(100*sum(vec)/(len(seeds)*n),7),
                unanimous_carry=sum(min(r['delta'])>0 for r in items),
                unanimous_reset=sum(max(r['delta'])<0 for r in items))
    if seeds==SEEDS:
        result['direction']=direction(vec)
        result['omit_pp']=[round(100*(sum(vec)-x)/(2*n),7) for x in vec]
    return result
def metadata(e,frequencies):
    assert sha(e/'Subgroups/membership.csv')=='e8c0c03f960065bad22e410dfe787de1d3ca6bb0986baf42eda3887484934c33'
    assert sha(e/'Visual/eligible_items.csv')=='f888f07009e46dee3d5a9b79634d7e8444ef91336ca89347a4750d5864880686'
    assert sha(frequencies)=='d2c75a43235aa02a816b180bce24650a225f6acda2b1c7bd90daedbba048b28c'
    assert sha(e/'Training/splits.csv')=='dec3c6da79c7e23763effd42ab3a949471055e9df382162e0e0bfe948087fe9d'
    train=Counter(r['template_id'] for r in rows(e/'Training/splits.csv') if r['split']=='train')
    assert sum(train.values())==4726
    freq=defaultdict(Counter)
    for t in rows(frequencies):
        f=freq[t['template_id']];i=int(t['option_index'])
        assert i not in f and int(t['train_n'])>0
        f[i]=int(t['train_n'])
    data={'test':{},'dev':{}}
    for r in rows(e/'Subgroups/membership.csv'):
        part=data[r['split']];i=r['question_id'];assert i not in part
        part[i]=r
        if r['split']=='test':
            f=freq[r['template_id']];most=f.most_common(2)
            mode=str(most[0][0]) if most and (len(most)==1 or most[0][1]>most[1][1]) else ''
            assert all(0<=v<int(r['options']) for v in f)
            assert train[r['template_id']]==sum(f.values())==int(r['train_count']) and r['train_mode']==mode
    test=data['test']
    assert len(test)==2017 and len(data['dev'])==1719 and not (test.keys()&data['dev'].keys())
    parent={i:i for i in test}
    def root(i):
        while i!=parent[i]:i=parent[i]
        return i
    for attr in ('image_group','template_id'):
        for v in by(test.values(),attr).values():
            for r in v:
                a,b=sorted((root(r['question_id']),root(v[0]['question_id'])))
                parent[b]=a
    for i in test:test[i]['joint']=root(i)
    assert len(by(test.values(),'joint'))==1587 and len(by(test.values(),'image_group'))==1799
    return data
def pair(data,folder,x,seeds,u=0):
    d=data['dev' if u else 'test'];pred={}
    for s in seeds:
        for a in ('carry','reset'):
            name=f'{s}-{a}';check=x['checks'][name]
            assert check['seed']==s and check['arm']==a and check['reload_verified']
            vals=rows(folder/f'{name}-{u or "test"}.csv')
            assert len(vals)==len(d) and {r['id'] for r in vals}==d.keys()
            pred[s,a]={}
            for r in vals:
                i=r['id'];z=d[i];p=int(r['prediction'])
                assert z['image_group']==r['group'] and z['gold']==r['answer'] and 0<=p<int(z['options'])
                assert int(r['step'])==(u or check['selected']) and int(r['nfe'])==48
                assert int(r['correct'])==int(p==int(z['gold']))
                pred[s,a][i]=p
            if u:assert sum(int(r['correct']) for r in vals)/len(vals)==check['dev'][str(u)]
    res=[]
    for i in sorted(d,key=int):
        r=d[i];g=int(r['gold']);cp=[pred[s,'carry'][i] for s in seeds];rp=[pred[s,'reset'][i] for s in seeds]
        c=[int(t==g) for t in cp];b=[int(t==g) for t in rp]
        res.append(dict(r,cp=cp,rp=rp,C=c,R=b,delta=[a-b for a,b in zip(c,b)]))
    return res
def analyze(e,folder,freq,x,seeds=SEEDS):
    assert seeds in (SEEDS,(42,)) and x['archives']['23']==Z42
    full=seeds==SEEDS
    if full:assert set(x['archives'])=={'23','48','56'} and len(x['checks'])==6
    data=metadata(e,freq);v=pair(data,folder,x,seeds);skills=by(v,'skill')
    assert len(skills)==115
    mag=skills[FOUR[0]];bins=by(mag,'template_id')
    same={k:r for k,r in bins.items() if len(by(r,'gold'))>=2 and len(by(r,'image_group'))==len(r)}
    elig=[r for g in same.values() for r in g]
    assert {r['question_id'] for r in elig}=={r['id'] for r in rows(e/'Visual/eligible_items.csv') if r['scope']=='magnetic'}
    assert len(same)==17 and len(elig)==53 and len(mag)==78 and len(bins)==36
    assert all(int(r['train_count'])>0 and r['options']=='3' for r in mag)
    groups=dict(all=v,four=[r for r in v if r['skill'] in FOUR],rest=[r for r in v if r['skill'] not in FOUR],
                other=[r for r in v if r['skill']!=FOUR[0]],visual=elig,
                conflict=[r for r in mag if r['train_mode'] and r['train_mode']!=r['gold']],
                agree=[r for r in mag if r['train_mode']==r['gold']],tie=[r for r in mag if not r['train_mode']],
                matched=[r for r in v if int(r['train_count'])],unmatched=[r for r in v if not int(r['train_count'])],
                newstem=[r for r in v if r['known_stem']=='0'])
    groups['visual_conflict']=[r for r in elig if r['train_mode'] and r['train_mode']!=r['gold']]
    assert len(groups['visual_conflict'])==32
    for i,k in enumerate(FOUR):groups['skill'+str(i)]=skills[k]
    for pos in range(3):groups['position'+str(pos)]=[r for r in mag if int(r['gold'])==pos]
    assert [len(groups[k]) for k in ('four','rest','conflict','agree','tie','newstem')]==[242,1775,44,24,10,647]
    stats={k:measure(r,seeds) for k,r in groups.items()}
    for k in ('all','rest','other','four','visual','conflict','agree','newstem','unmatched'):
        for key in (['image_group','joint'] if k in ('all','rest','other') else ['joint']):
            stats[k][key+'_ci']=interval(groups[k],key,len(seeds))
    paired=x.get('summary')
    if full:
        for s,a,t in zip(seeds,stats['all']['seed_counts'],paired['pairs'],strict=True):assert dict(a,seed=s)==t
        assert paired['groups']==1799 and paired['draws']==10000
        assert np.allclose([stats['all']['pp'],*stats['all']['image_group_ci']],[paired[k] for k in ['pp','low','high']],atol=1.e-7,rtol=0)
    counts={k:measure(r,seeds) for k,r in sorted(skills.items())}
    test=[]
    for k,g in skills.items():
        parts=by(g,'joint')
        test.append((signflip([sum(sum(r['delta']) for r in p) for p in parts.values()]),k))
    mx=Fraction(0)
    for i,(p,k) in enumerate(sorted(test)):
        mx=max(mx,min(Fraction(1),(115-i)*p))
        counts[k].update(p=float(p),holm=float(mx))
    dist=Counter(r['direction'] for r in counts.values()) if full else {}
    allcorrect=[]
    for j in range(len(seeds)):
        allcorrect.append([sum(all(r[arm][j] for r in g) for g in same.values()) for arm in ('C','R')])
    modepick={}
    for name in ('conflict','agree'):
        modepick[name]=[[sum(r[key][j]==int(r['train_mode']) for r in groups[name]) for key in ('cp','rp')] for j in range(len(seeds))]
    # The discovery pair fixes the scopes, never the signs or ranks at the two remaining seeds.
    assert set(sorted(counts,key=lambda k:-counts[k]['net'][-1])[:4])==set(FOUR)
    assert stats['all']['seed_counts'][-1]==dict(carry=1797,reset=1746,win=115,loss=64,net=51,changed=199)
    assert [stats[k]['net'][-1] for k in ['skill0','skill1','skill2','skill3','rest','visual','conflict','agree','tie']]==[20,8,6,6,11,12,15,2,3]
    assert allcorrect[-1]==[12,4] and modepick['conflict'][-1]==[4,13]
    assert sum(max(Counter(r['gold'] for r in vv).values()) for vv in same.values())==32
    assert stats['four']['seed_counts'][-1]['win']==48 and stats['four']['seed_counts'][-1]['loss']==8
    assert stats['visual_conflict']['net'][-1]==10
    for k in ('visual','conflict','visual_conflict','agree','tie','skill0','four','rest'):
        r=stats[k]
        if full:r['non42_pp']=r['omit_pp'][-1]
    for j,s in enumerate(seeds):
        assert sum(b['net'][j] for b in counts.values())==stats['all']['net'][j]
        assert sum(stats[k]['net'][j] for k in ('conflict','agree','tie'))==stats['skill0']['net'][j]
    out={}
    def emit(fn,header,content):
        buf=io.StringIO();w=csv.writer(buf,lineterminator='\n');w.writerow(header);w.writerows(content)
        out[fn+'.csv']=buf.getvalue().encode()
    emit('items','id skill template_id image_group gold train_mode train_n known_stem selected_four visual53'.split()+[f'{k}_{s}' for s in seeds for k in ['carry','reset','net']],
         [[r['question_id'],r['skill'],r['template_id'],r['image_group'],r['gold'],r['train_mode'],r['train_count'],r['known_stem'],int(r['skill'] in FOUR),int(r in elig),*[i for j in range(len(seeds)) for i in (r['cp'][j],r['rp'][j],r['delta'][j])]] for r in v])
    emit('skills',['skill','n',*[f'net_{s}' for s in seeds],'mean_pp','direction','carry_only_every_seed','reset_only_every_seed','p','p_holm'],
         [[k,r['n'],*r['net'],r['pp'],r.get('direction',''),r['unanimous_carry'],r['unanimous_reset'],r['p'],r['holm']] for k,r in counts.items()])
    emit('paired','scope seed n carry reset win loss changed net'.split(),
         [[k,s,r['n'],*[part[name] for name in 'carry reset win loss changed net'.split()]] for sets in (stats,counts) for k,r in sets.items() for s,part in zip(seeds,r['seed_counts'])])
    if full:
        emit('sensitivity',['scope','n','direction','omit_13_pp','omit_21_pp','omit_42_pp'],
             [[k,r['n'],r['direction'],*r['omit_pp']] for sets in (stats,counts) for k,r in sets.items()])
    emit('templates','template_id seed n carry reset carry_all reset_all'.split(),
         [[k,s,len(vv),*[sum(r[key][j] for r in vv) for key in ('C','R')],*[int(all(r[key][j] for r in vv)) for key in ('C','R')]] for k,vv in sorted(same.items()) for j,s in enumerate(seeds)])
    dev=[]
    for u in (2250,2500,2750,3000):
        ds=pair(data,folder,x,seeds,u)
        for j,s in enumerate(seeds):
            for name,sub in [('all',ds),('four',[r for r in ds if r['skill'] in FOUR]),('rest',[r for r in ds if r['skill'] not in FOUR])]:
                dev.append([s,u,name,len(sub),*[sum(r[k][j] for r in sub) for k in ('C','R','delta')]])
    emit('validation','seed step scope n carry reset net'.split(),dev)
    diffs=[a-b for a,b in modepick['conflict']]
    mode_dir=direction(diffs).replace('carry','more').replace('reset','fewer') if full else None
    obj=dict(mode_direction=mode_dir,mode_delta=diffs,seeds=list(seeds),scope=stats,directions=dict(dist),templates=allcorrect,mode_choices=modepick,
             skills_holm_below_05=sum(r['holm']<.05 for r in counts.values()),min_holm=min(r['holm'] for r in counts.values()),
             discovery=list(FOUR),validation_nets=[a[-1] for a in dev if a[2]=='all'])
    out['summary.json']=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    return obj,out
if __name__=='__main__':
    here=P(__file__).resolve().parent;e=here.parents[1];folder=here.parent
    x=read(folder/'result.json')
    d,files=analyze(e,folder,here/'frequencies.csv',x)
    for fn,data in files.items():assert (here/fn).read_bytes()==data,fn
    print('Reproduced all 115 skills, 2,017 items, 17 template families, training modes and validation comparisons for seeds',d['seeds'])

