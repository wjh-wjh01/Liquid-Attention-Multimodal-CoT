"""Descriptive checks of sealed, already fitted ScienceQA models. No training or inference."""
from pathlib import Path
import json,itertools,csv,gzip,hashlib,collections,statistics,sys
D=Path(__file__).resolve().parent
import io
if not __debug__:raise RuntimeError('Verification requires Python without optimization')
if sys.argv[1:] not in ([],['--export']):raise SystemExit('Use no options to audit, or --export to generate the tables')
writing=bool(sys.argv[1:])
E=D.parent
S=(13,21,42);M=('rk4','discrete');H=('48','56');K=M;N=2017
def read(name):
    with (E/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verify(name,content):
    path=D/name
    if writing:path.write_bytes(content)
    elif content!=path.read_bytes():raise ValueError('Different results in '+name)
def dump(file,records):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    verify(file+'.csv',f.getvalue().encode('utf-8-sig'))
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
assert sha(E/'Subgroups/membership.csv')=='e8c0c03f960065bad22e410dfe787de1d3ca6bb0986baf42eda3887484934c33'
assert sha(E/'CrossSolver/scores.jsonl.gz')=='4a61f34d337d90980f6e1867afbe8b45ba1a6ef01aba528e21118be6d06ee033'
items={r['question_id']:r for r in read('Subgroups/membership.csv') if r['split']=='test'}
gold={q:int(r['gold']) for q,r in items.items()}
assert len(gold)==N
initial=json.loads((E/'Training/receipts/runs.json').read_bytes())
draws={(r['run'],int(r['step'])):r['draw_sha256'] for r in read('Training/receipts/steps.csv')}
for s in S:
    a,b=[f'{m}-{s}' for m in M]
    assert initial[a]['initial_sha256']==initial[b]['initial_sha256']
    assert all(draws[a,i]==draws[b,i] for i in range(1,3001))
assert len({initial[f'rk4-{s}']['initial_sha256'] for s in S})==3
v=collections.defaultdict(dict)
for r in read('answers.csv'):
    if r['method']=='mcout_multi':continue
    assert r['method'] in M and int(r['seed']) in S
    key=('formal','native',r['method'],int(r['seed']))
    q=r['question_id'];assert q not in v[key] and int(r['answer'])==gold[q]
    v[key][q]=int(r['prediction'])
margins={}
with gzip.open(E/'CrossSolver/scores.jsonl.gz','rt') as f:
    for line in f:
        h,m,s,k,q,g,y,p,l,c,*_=json.loads(line)
        key=(h,k,m,s)
        assert q not in v[key] and gold[q]==y and p==l.index(max(l)) and g==items[q]['image_group'] and c==48
        v[key][q]=p
        z=sorted(l);margins[h,k,m,s,q]=z[-1]-z[-2]
assert len(v)==30 and all(set(t)==set(gold) for t in v.values())
for r in read('by-seed.csv'):
    if r['method']=='mcout_multi':continue
    assert r['method'] in M and int(r['seed']) in S
    assert sum(z==gold[q] for q,z in v['formal','native',r['method'],int(r['seed'])].items())==int(r['correct'])
def category(a,b,y):
    return 'same' if a==b else 'gain' if a==y else 'loss' if b==y else 'wrong'
def summary(h,k,kind,a,b,c,**fields):
    n=sum(c.values());changed=n-c['same'];net=c['gain']-c['loss']
    return dict(device=h,inference=k,comparison=kind,seed_left=a,seed_right=b,**fields,pairs=n,changed=changed,gain=c['gain'],loss=c['loss'],wrong_to_wrong=c['wrong'],net=net,change_pct=100*changed/n if n else None,gap_pp=100*net/n if n else None)
def pool(h,kk,kind,a,b,pairs):
    c=collections.Counter()
    for k,(m,i,w,j) in itertools.product(kk,pairs):
        l,r=v[h,k,m,i],v[h,k,w,j]
        c.update(category(l[q],r[q],gold[q]) for q in gold)
    return summary(h,'both' if len(kk)==2 else kk[0],kind,a,b,c)
allrows=[];sep=[];sensitivity=[];perms=[];stable=[]
for h in ('formal',*H):
    rules=['native'] if h=='formal' else K
    for kk in ([rules] if h=='formal' else [[k] for k in K]+[rules]):
        ktag='both' if len(kk)==2 else kk[0]
        for i,j in itertools.product(S,S):
            r=pool(h,kk,'matched' if i==j else 'mismatched',i,j,[('rk4',i,'discrete',j)])
            allrows.append(r)
        for m,(i,j) in itertools.product(M,itertools.combinations(S,2)):
            allrows.append(pool(h,kk,'within_'+m,i,j,[(m,i,m,j)]))
        for kind,test in [('matched_mean',lambda i,j:i==j),('off_diagonal_mean',lambda i,j:i!=j)]:
            r=pool(h,kk,kind,'all','all',[('rk4',i,'discrete',j) for i,j in itertools.product(S,S) if test(i,j)])
            allrows.append(r)
        for m in M:
            allrows.append(pool(h,kk,'within_mean_'+m,'all','all',[(m,i,m,j) for i,j in itertools.combinations(S,2)]))
        for drop in ['none',*S]:
            keep=[s for s in S if s!=drop]
            r=pool(h,kk,'omit_'+str(drop),' '.join(map(str,keep)),' '.join(map(str,keep)),[('rk4',s,'discrete',s) for s in keep])
            sensitivity.append(r)
        for p in itertools.permutations(S):
            r=pool(h,kk,'permutation','13-21-42','-'.join(map(str,p)),[('rk4',i,'discrete',j) for i,j in zip(S,p)])
            perms.append(r)
            assert r['net']==sensitivity[-4]['net']
        # The held-out seed and truth play no role in determining seed disagreement for either method.
        for hold in (*S,'all'):
            bins=collections.defaultdict(collections.Counter)
            for k,s in itertools.product(kk,S if hold=='all' else [hold]):
                i,j=[b for b in S if b!=s]
                for q in gold:
                    unstable=sum(v[h,k,m,i][q]!=v[h,k,m,j][q] for m in M)
                    t=category(v[h,k,'rk4',s][q],v[h,k,'discrete',s][q],gold[q])
                    bins['variable' if unstable else 'stable'][t]+=1
            for tag in ['stable','variable']:
                sep.append(summary(h,ktag,'other_two_'+tag,hold,hold,bins[tag]))
        # A separate descriptive check requiring stable predictions within each rule across all three fits.
        count=collections.Counter()
        for k,q in itertools.product(kk,gold):
            m1,m2=[{v[h,k,m,s][q] for s in S} for m in M]
            if len(m1)==len(m2)==1:count[category(next(iter(m1)),next(iter(m2)),gold[q])]+=1
        stable.append(summary(h,ktag,'both_constant_all_seeds','all','all',count))
for h in H:
    for a in read('AnswerVariation/seed.csv'):
        if a['host']!=h:continue
        b=next(r for r in allrows if r['device']==h and r['inference']==a['inference'] and r['comparison']=='matched' and str(r['seed_left'])==a['seed'])
        assert [b[f] for f in ('pairs','changed','gain','loss','wrong_to_wrong','net')]==[int(a[f]) for f in ('pairs','changed','gained','lost','wrong_to_wrong','net')]
    for a in read('AnswerVariation/same_training_across_seeds.csv'):
        if a['host']!=h:continue
        b=next(r for r in allrows if r['device']==h and r['inference']==a['inference'] and r['comparison']=='within_'+a['training'] and str(r['seed_left'])==a['seed_a'] and str(r['seed_right'])==a['seed_b'])
        assert b['changed']==int(a['changed'])
for a in read('paired-counts.csv'):
    b=next(r for r in allrows if r['device']=='formal' and r['comparison']=='matched' and r['seed_left']==int(a['seed']))
    assert [b[f] for f in ('gain','loss','net')]==[int(a[f]) for f in ('rk4_only','discrete_only','net_correct')]
for r in sensitivity:
    if r['comparison']!='omit_none':continue
    part=[a for a in sep if a['device']==r['device'] and a['inference']==r['inference'] and a['seed_left']=='all']
    assert all(sum(a[k] for a in part)==r[k] for k in ('pairs','changed','gain','loss','net','wrong_to_wrong'))
for n,r in [('seed_pairs',allrows),('omit_seed',sensitivity),('permutations',perms),('other_two_seeds',sep),('both_constant',stable)]:dump(n,r)
three=[];gaps=[];concentration=[]
for h in ('formal','48','56'):
    kk=['native'] if h=='formal' else list(K)
    for k in kk:
        for m in M if h!='formal' else []:
            c=collections.defaultdict(list)
            for i,j in itertools.combinations(S,2):
                for q in gold:
                    t='changed' if v[h,k,m,i][q]!=v[h,k,m,j][q] else 'unchanged'
                    c[t].extend([margins[h,k,m,z,q] for z in (i,j)])
            gaps.append(dict(device=h,inference=k,training=m,within_changed_median=statistics.median(c['changed']),within_same_median=statistics.median(c['unchanged'])))
        t=collections.defaultdict(collections.Counter)
        for q in gold:
            signs=[category(v[h,k,'rk4',i][q],v[h,k,'discrete',i][q],gold[q]) for i in S]
            gain=signs.count('gain');loss=signs.count('loss')
            t[gain,loss]['distinct_questions']+=1
            t[gain,loss]['corrected']+=gain
            t[gain,loss]['lost']+=loss
            t[gain,loss]['changed_wrong']+=signs.count('wrong')
            t[gain,loss]['net']+=gain-loss
        for (g,l),a in sorted(t.items()):
            three.append(dict(device=h,inference=k,seed_gains=g,seed_losses=l,**a))
        for i in (0,1,2,3):
            members=[a for (g,l),a in t.items() if abs(g-l)==i]
            if members:concentration.append(dict(device=h,inference=k,absolute_gap=i,questions=sum(a['distinct_questions'] for a in members),net=sum(a['net'] for a in members)))
dump('seed_vote_patterns',three);dump('seed_vote_counts',concentration);dump('within_margins',gaps)
held=[]
focus={'Analyze data to compare properties of planets','Identify and select countries of the Caribbean'}
bins=collections.defaultdict(collections.Counter)
for s in S:
    i,j=[z for z in S if z!=s]
    for q in gold:
        variable=any(v['formal','native',m,i][q]!=v['formal','native',m,j][q] for m in M)
        group='variable' if variable else 'stable'
        sub='two' if items[q]['skill'] in focus else 'other_113'
        region='matched' if int(items[q]['train_count']) else 'unmatched'
        a,b=[v['formal','native',m,s][q] for m in M]
        label=category(a,b,gold[q])
        held.append(dict(question_id=q,held_out=s,other_a=i,other_b=j,
            rk4_a=v['formal','native','rk4',i][q],rk4_b=v['formal','native','rk4',j][q],
            discrete_a=v['formal','native','discrete',i][q],discrete_b=v['formal','native','discrete',j][q],
            rk4_varies=int(v['formal','native','rk4',i][q]!=v['formal','native','rk4',j][q]),
            discrete_varies=int(v['formal','native','discrete',i][q]!=v['formal','native','discrete',j][q]),
            group=group,rk4=a,discrete=b,gold=gold[q],outcome=label,skill=items[q]['skill'],template=region))
        for z in (s,'all'):
            for tag in [sub,region,'all']:
                bins[group,z,tag][label]+=1
out=[summary('formal','native','other_two_'+g,s,s,c,subset=tag) for (g,s,tag),c in bins.items()]
dump('formal_breakdown',out)
for g in ('stable','variable'):
    for s in (*S,'all'):
        values={r['subset']:r['net'] for r in out if r['comparison']=='other_two_'+g and r['seed_left']==s}
        assert values['two']+values['other_113']==values['matched']+values['unmatched']==values['all']

assert len(held)==len({(r['question_id'],r['held_out']) for r in held})==6051
for r in held:
    assert {r['other_a'],r['other_b'],r['held_out']}==set(S)
    for m in M:assert r[m+'_varies']==int(r[m+'_a']!=r[m+'_b'])
    assert bool(r['rk4_varies'] or r['discrete_varies'])==(r['group']=='variable')
dump('item_seed',held)
def formal(a):return [r for r in a if r['device']=='formal']
def retest(a):return [r for r in a if r['inference']=='both' and r['seed_left']=='all']
for r in formal(sep):
    group=r['comparison'].split('_')[-1];seed=r['seed_left']
    c=collections.Counter(x['outcome'] for x in held if x['group']==group and seed in ('all',x['held_out']))
    assert summary('formal','native',r['comparison'],seed,seed,c)==r
assert [round(r['gap_pp'],3) for r in sensitivity if r['inference']=='both' and r['comparison']=='omit_42']==[0.087,0.149]
report=dict(folds=formal(sep),omissions=formal(sensitivity),retests=retest(sep),profiles=formal(three),concentration=formal(concentration),
    breakdown=[r for r in out if r['seed_left']=='all'],pairing=[r for r in formal(allrows) if r['seed_left']=='all'])
verify('summary.json',(json.dumps(report,indent=2,sort_keys=True)+'\n').encode())
if not writing:assert json.loads((E/'results.json').read_bytes())['seed_sensitivity']==report
print('PASS: 6,051 held-out question-seed pairs, 3 omissions, 6 permutations, 48,408 crossover predictions')
