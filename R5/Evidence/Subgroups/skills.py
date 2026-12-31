"""Exploratory sensitivity of ScienceQA accuracy across official skills.

Inputs are the same paired, validated arrays as the R5 subgroup analysis.
No model, network or additional split selection is used.
"""
import collections,itertools
from fractions import Fraction
import numpy as np

SEEDS=(13,21,42)
PROFILES=('higher_all','higher_tied','all_tied','lower_tied','lower_all','mixed')
PLANETS='Analyze data to compare properties of planets'
ISLANDS='Identify and select countries of the Caribbean'
OBJECT='Identify properties of an object'
MULTIPLE='Compare properties of objects'
DISPLAY=[(PLANETS,'Planetary properties'),(ISLANDS,'Caribbean countries'),
 ('Compare magnitudes of magnetic forces','Magnetic force magnitudes'),
 ('Diffusion across membranes','Membrane diffusion'),(MULTIPLE,'Compare objects'),
 (OBJECT,'Identify a property'),('Describe ecosystems','Describe ecosystems'),
 ('Use Punnett squares to calculate ratios of offspring types','Offspring ratios')]
def need(x,msg):
    if not x:raise ValueError(msg)
def profile(d):
    lo,hi=min(d),max(d)
    if lo>0:return PROFILES[0]
    if hi<0:return PROFILES[4]
    if lo==hi==0:return PROFILES[2]
    if lo==0:return PROFILES[1]
    if hi==0:return PROFILES[3]
    return PROFILES[5]
def test(blocks):
    # Exact two-sided sign-flip distribution. Zero blocks cancel from the ratio.
    pmf={0:1}; cutoff=abs(sum(blocks)); nz=0
    for k in blocks:
        if not k:continue
        nz+=1
        alt=collections.Counter()
        for t,n in pmf.items():
            alt[t+k]+=n;alt[t-k]+=n
        pmf=alt
    need(sum(pmf.values())==2**nz,'sign mass')
    return Fraction(sum(n for t,n in pmf.items() if abs(t)>=cutoff),2**nz)
def adjust(rows,key):
    highest=Fraction(0)
    for j,r in enumerate(sorted(rows,key=lambda x:x['p'])):
        highest=max(highest,min(Fraction(1),(len(rows)-j)*r['p']))
        r[key]=float(highest)
def summary(x,y):
    d=x-y;n=len(d);net=int(d.sum());z=[int(i)for i in d.sum(0)]
    need(n>0 and d.shape==(n,3) and net==sum(z),'paired shape')
    return dict(n=n,left_pct=100*int(x.sum())/(3*n),right_pct=100*int(y.sum())/(3*n),
        net=net,gap_pp=100*net/(3*n),**dict(zip(('net_13','net_21','net_42'),z)),
        profile=profile(z),left_only=int((d>0).sum()),right_only=int((d<0).sum()),
        left_only_all_seeds=int((d>0).all(1).sum()),right_only_all_seeds=int((d<0).all(1).sum()))
def analyze(role,a,p,v,idx,methods,output):
    labels=sorted({r['skill']for r in a});n=len(a)
    need(len(labels)==(115 if role=='test' else 99),'skill coverage')
    ix={k:np.array([i for i,r in enumerate(a)if r['skill']==k]) for k in labels}
    matched=np.array([int(r['train_count'])>0 for r in a])
    contrasts=list(itertools.combinations(methods,2))
    details=output['skills-by-seed.csv'];groups=output['skills-by-template.csv']
    checks=output['skills-test.csv'];discord=output['skills-discordant.csv']
    for left,right in contrasts:
        for k,ii in ix.items():
            x,y=v[left][ii],v[right][ii];d=x-y
            common=dict(split=role,left=left,right=right,skill=k)
            for j,s in enumerate(SEEDS):
                details.append(dict(**common,seed=s,n=len(ii),left_correct=int(x[:,j].sum()),right_correct=int(y[:,j].sum()),
                    left_only=int((d[:,j]>0).sum()),right_only=int((d[:,j]<0).sum()),net=int(d[:,j].sum()),gap_pp=100*int(d[:,j].sum())/len(ii)))
            for scope,keep in [('all',ii),('matched',ii[matched[ii]]),('unmatched',ii[~matched[ii]])]:
                if len(keep):groups.append(dict(**common,scope=scope,**summary(v[left][keep],v[right][keep])))
            if role!='test':continue
            row=summary(x,y)
            blocks=collections.defaultdict(list)
            for i in ii:blocks[int(idx[i])].append(int((v[left][i]-v[right][i]).sum()))
            counts=[sum(b)for b in blocks.values()]
            leave=[100*(row['net']-sum(b))/(3*(len(ii)-len(b))) for b in blocks.values() if len(b)<len(ii)]
            need(sum(counts)==row['net'],'component net')
            checks.append(dict(left=left,right=right,skill=k,**row,matched=int(matched[ii].sum()),
                  familiar_stem=sum(int(a[i]['known_stem'])for i in ii),familiar_skill=sum(int(a[i]['known_skill'])for i in ii),
                  image_groups=len({a[i]['image_group']for i in ii}),templates=len({a[i]['template_id']for i in ii}),
                  components=len(blocks),nonzero_components=sum(b!=0 for b in counts),largest_component=max(map(len,blocks.values())),
                  leave_one_min_pp=min(leave,default=''),leave_one_max_pp=max(leave,default=''),p=test(counts)))
            for i in ii:
                if np.all(v[left][i]>v[right][i]) or np.all(v[left][i]<v[right][i]):
                    discord.append(dict(left=left,right=right,skill=k,question_id=a[i]['question_id'],matched=int(matched[i]),
                         correct_method=left if v[left][i,0] else right,answer=a[i]['gold'],
                         **{f'{side}_{s}':int(p[m][i,j])for side,m in [('left',left),('right',right)]for j,s in enumerate(SEEDS)}))
    if role!='test':return
    need(len(checks)==115*len(contrasts),'test family')
    adjust(checks,'holm_all')
    for left,right in contrasts:
        rows=[r for r in checks if (r['left'],r['right'])==(left,right)]
        need(len(rows)==115 and sum(r['n']for r in rows)==n,'pair coverage')
        adjust(rows,'holm_pair')
        for r in rows:r['p']=float(r['p'])
        cnt=collections.Counter(r['profile']for r in rows)
        z=dict(left=left,right=right,**{k:cnt[k] for k in PROFILES},mean_higher=sum(r['net']>0 for r in rows),
               mean_tied=sum(r['net']==0 for r in rows),mean_lower=sum(r['net']<0 for r in rows),
               perfect=sum(r['left_pct']==r['right_pct']==100 for r in rows),under_ten=sum(r['n']<10 for r in rows),
               min_holm_pair=min(r['holm_pair']for r in rows),below_05_pair=sum(r['holm_pair']<.05 for r in rows),
               min_holm_all=min(r['holm_all']for r in rows),below_05_all=sum(r['holm_all']<.05 for r in rows))
        output['skills-summary.csv'].append(z)
        for scope,ids in [('two_labels',np.r_[ix[PLANETS],ix[ISLANDS]]),('other_labels',np.array([j for j,r in enumerate(a)if r['skill'] not in (PLANETS,ISLANDS)]))]:
            output['skills-sensitivity.csv'].append(dict(left=left,right=right,scope=scope,**summary(v[left][ids],v[right][ids])))
def run(panels,methods):
    out={f'skills-{k}.csv':[]for k in ('test','summary','by-seed','by-template','discordant','sensitivity')}
    for role in ['test','dev']:analyze(role,*panels[role],methods,out)
    z=out['skills-summary.csv'][0];rows={r['skill']:r for r in out['skills-test.csv']if r['right']=='discrete'}
    need([z[k]for k in PROFILES]==[2,12,61,17,0,23] and [z['mean_higher'],z['mean_tied'],z['mean_lower'],z['perfect'],z['under_ten']]==[22,70,23,51,69],'six-fit skill counts')
    need(z['min_holm_pair']==.224609375 and z['below_05_pair']==0,'six-fit adjustment')
    need({k for k,r in rows.items()if abs(r['net'])>=5}=={k for k,t in DISPLAY},'fixed display set')
    need({k for k,r in rows.items()if r['profile']=='higher_all'}=={PLANETS,ISLANDS},'concentration')
    need([r['net']for r in out['skills-sensitivity.csv'][:2]]==[24,-4],'post hoc subset')
    need(len(out['skills-by-seed.csv'])==(115+99)*3*len(out['skills-summary.csv']),'seeds by skill')
    repeat={(r['question_id'],r['skill'],r['correct_method'],r['matched'])for r in out['skills-discordant.csv']if r['right']=='discrete'}
    need(repeat=={('4263','Compare concentrations of solutions','rk4',1)}|{(q,OBJECT,'discrete',0)for q in ('5180','8403','17936')},'discordant IDs')
    first=rows[PLANETS];second=rows[ISLANDS]
    need((first['components'],first['largest_component'],first['familiar_stem'],first['familiar_skill'],second['familiar_stem'],second['matched'])==(7,23,0,0,45,1),'support')
    need((rows[OBJECT]['net'],rows[MULTIPLE]['net'])==(-10,8),'object counts')
    for split,scope,key,expected in [('test','unmatched',OBJECT,[-1,-1,-8]),('dev','all',OBJECT,[2,-1,5]),('dev','all',MULTIPLE,[-2,-5,-1]),('dev','all',PLANETS,[1,0,0]),('dev','all',ISLANDS,[-1,1,5])]:
        t=next(r for r in out['skills-by-template.csv']if r['right']=='discrete' and r['split']==split and r['scope']==scope and r['skill']==key)
        need([t['net_'+str(s)]for s in SEEDS]==expected,'diagnostic consistency')
    need(rows[PLANETS]['holm_pair']==1 and rows[ISLANDS]['holm_pair']==.4453125 and rows[DISPLAY[2][0]]['holm_pair']==.224609375,'adjusted skill values')
    need(rows[OBJECT]['n']-rows[OBJECT]['matched']==23,'single object support')
    for k,n,net in ((OBJECT,18,6),(MULTIPLE,73,-8),(PLANETS,4,1),(ISLANDS,30,5)):
        x=next(r for r in out['skills-by-template.csv'] if r['right']=='discrete' and r['split']=='dev' and r['scope']=='all' and r['skill']==k)
        need(x['n']==n and x['net']==net,'validation direction')
    shown=[]
    for skill,short in DISPLAY:
        r=rows[skill];row=dict(skill=skill,label=short,n=r['n'],rk4=r['left_pct'],discrete=r['right_pct'],
            net=[r['net_'+str(s)]for s in SEEDS],gap_pp=r['gap_pp'])
        if len(methods)==3:
            pair=[t for t in out['skills-test.csv'] if t['skill']==skill and t['right']=='mcout_multi']
            need(len(pair)==2 and pair[0]['right_pct']==pair[1]['right_pct'],'third method')
            row['mcout_multi']=pair[0]['right_pct']
        shown.append(row)
    return dict(summary=out['skills-summary.csv'],display=shown,sensitivity=out['skills-sensitivity.csv'],total_tests=len(out['skills-test.csv'])),out
