"""Reconstruct post hoc skill, common-correct and order checks from prediction rows."""
from pathlib import Path as P
import json,csv,io,sys,hashlib,math,gzip,itertools,collections
if not __debug__ or sys.argv[1:] not in ([],['--export']):raise SystemExit('use python3 -I -B audit.py')
D=P(__file__).resolve().parent;E=D.parent
def load(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def rows(p):
 with (E/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,b):
 if sys.argv[1:]:(D/name).write_bytes(b)
 else:assert (D/name).read_bytes()==b,name
def table(name,data):
 f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 write(name+'.csv',f.getvalue().encode('utf-8-sig'))
S=[13,21,42];M=['rk4','discrete'];diff='Diffusion across membranes'
assert sha((E/'Subgroups/membership.csv').read_bytes())=='e8c0c03f960065bad22e410dfe787de1d3ca6bb0986baf42eda3887484934c33'
meta={r['question_id']:r for r in rows('Subgroups/membership.csv')}
qs={sp:[q for q,v in meta.items() if v['split']==sp] for sp in ('test','dev')}
test=qs['test'];assert len(test)==2017 and len(qs['dev'])==1719
skill=lambda q:meta[q]['skill']
nopt=lambda q:int(meta[q]['options'])
y=lambda q:int(meta[q]['gold'])
fits={(r['method'],int(r['seed'])):(int(r['selected_update']),r['weights_sha256']) for r in rows('training-work.csv') if r['method'] in M}
assert set(fits)==set(itertools.product(M,S))
pred={}
for sp,file,step in [('test','answers.csv','selected_step'),('dev','validation-answers.csv','step')]:
 for r in rows(file):
  m,s,q=r['method'],int(r['seed']),r['question_id']
  if m=='mcout_multi':continue
  if sp=='dev' and int(r[step])!=fits[m,s][0]:continue
  z=int(r['prediction'])
  assert int(r[step])==fits[m,s][0] and meta[q]['split']==sp and r['image_group']==meta[q]['image_group'] and y(q)==int(r['answer']) and 0<=z<nopt(q) and int(r['correct'])==(z==y(q)) and (q,m,s) not in pred
  pred[q,m,s]=z
assert len(pred)==6*3736
def ok(q,m,s):return pred[q,m,s]==y(q)
def count(items,s):
 a=sum(ok(q,'rk4',s) for q in items);b=sum(ok(q,'discrete',s) for q in items)
 g=sum(ok(q,'rk4',s) and not ok(q,'discrete',s) for q in items)
 l=sum(ok(q,'discrete',s) and not ok(q,'rk4',s) for q in items)
 assert a-b==g-l
 return dict(n=len(items),rk4=a,discrete=b,gain=g,loss=l,net=a-b)
skills={t:[q for q in test if skill(q)==t] for t in sorted(set(map(skill,test)))}
by={t:[count(q,s) for s in S] for t,q in skills.items()}
top=sorted(skills,key=lambda t:(-by[t][2]['net'],-len(skills[t]),t))[:3]
assert len(skills)==115 and [by[t][2]['net'] for t in top]==[7]*3 and sum(by[t][2]['net']>=7 for t in skills)==3
full=[dict(skill=t,seed=s,**r)for t in skills for s,r in zip(S,by[t])]
table('all_skills',full)
contrib={}
for name,group in [('three',[q for q in test if skill(q) in top]),('other112',[q for q in test if skill(q) not in top]),('all',test)]:
 contrib[name]=[count(group,s)for s in S]
table('contribution',[dict(subset=t,seed=s,**r)for t,group in list((t,by[t]) for t in top)+list(contrib.items()) for s,r in zip(S,group)])
assert [r['net'] for r in contrib['three']]==[1,8,21] and [r['net'] for r in contrib['other112']]==[-2,-6,-2]
split=[];ids=[]
for s in S:
 left=[i for i in S if i!=s]
 for q in test:
  held=all(ok(q,m,i) for i in left for m in M)
  ids.append(dict(held_out=s,question_id=q,skill=skill(q),other_four_correct=int(held),rk4_correct=int(ok(q,'rk4',s)),discrete_correct=int(ok(q,'discrete',s))))
 for flag in [1,0]:
  a=[r['question_id'] for r in ids if r['held_out']==s and r['other_four_correct']==flag]
  split.append(dict(seed=s,other_four_correct=flag,**count(a,s)))
assert [r['net'] for r in split]==[2,-3,1,1,18,1]
only42=[q for q in test if ok(q,'rk4',42) and not ok(q,'discrete',42)]
assert collections.Counter(sum(ok(q,'rk4',s) and not ok(q,'discrete',s) for s in S[:2]) for q in only42)=={0:66,1:22,2:1}
assert (split[4]['rk4'],split[4]['discrete'],split[4]['n'])==(1623,1605,1642)
table('correctness_groups',split);table('group_membership',ids)
formal=[]
for sp in ['dev','test']:
 for q in qs[sp]:
  if skill(q)==diff:
   assert nopt(q)==2
   formal.append(dict(split=sp,question_id=q,gold_slot=y(q)+1,**{m+str(s):pred[q,m,s]+1 for m,s in fits}))
table('diffusion_formal',formal)
assert len(formal)==18 and all(r['discrete42']==2 for r in formal)
assert [sum(r['gold_slot']==2 and r['split']==sp for r in formal)for sp in ['dev','test']]==[7,2]
ref={(r['method'],int(r['seed'])):r for r in rows('RepeatGrid/sources.csv') if r['condition']=='nfe48'}
def check(z,lr,idx):
 assert isinstance(z,int) and 0<=z<len(idx)
 assert len(idx)==len(lr) and all(map(math.isfinite,lr))
 assert z==max(range(len(idx)),key=lambda i:lr[idx[i]])
scores={};files=load(D/'sources.json')
assert len(files)==12
for log in files:
 info=log['meta'];m,s,k=info['method'],info['seed'],info['condition']
 assert k in ('nfe48','rotate') and (info['selected'],info['weights'])==fits[m,s] and log['name']==f'{m}-{s}-{k}.jsonl.gz'
 buf=gzip.decompress((D/log['name']).read_bytes())
 assert log['device']=='RTX 4090' and sha(buf)==log['sha256']
 if k=='nfe48':assert sha(buf)==ref[m,s]['sha256']
 for i,(q,line) in enumerate(zip(test,buf.splitlines(),strict=True)):
  x=json.loads(line);h=x.pop('sha256');z=x['raw_prediction'];a=list(range(nopt(q)))
  if k=='rotate':a=a[1:]+a[:1]
  assert h==sha(enc(x)) and x['token']==sha(enc(info)) and x['id']==q and x['index']==i and x['group']==meta[q]['image_group'] and x['answer']==y(q)
  assert x['new_to_original']==a and x['prediction']==a[z] and x['correct']==(a[z]==y(q)) and x['nfe']==48 and x['steps']==(12 if m=='rk4' else 48)
  check(z,x['choice_log_likelihoods'],a)
  scores[m,s,q,k]=(z,a[z])
assert len(scores)==24204
def paired(m,s,q,b,c):
 z,p=b;w,t=c
 return dict(method=m,seed=s,split=meta[q]['split'],question_id=q,skill=skill(q),options=nopt(q),gold=y(q)+1,original_slot=z+1,modified_slot=w+1,mapped=t+1,kept_position=int(z==w),changed_content=int(p!=t),before=int(p==y(q)),after=int(t==y(q)))
def summarize(rs):
 out=[]
 for m,s in itertools.product(M,S):
  for sp in ('test','dev'):
   data=[r for r in rs if (r['method'],r['seed'],r['split'])==(m,s,sp)]
   if not data:continue
   for label,slice_ in [('all',data),('binary',[r for r in data if r['options']==2]),('diffusion',[r for r in data if r['skill']==diff])]:
    v={k:sum(r[k]for r in slice_)for k in ('before','after','kept_position','changed_content')}
    gains=sum(r['after']>r['before'] for r in slice_);losses=sum(r['before']>r['after'] for r in slice_)
    assert v['after']-v['before']==gains-losses
    if label!='all':assert v['kept_position']==v['changed_content']
    out.append(dict(method=m,seed=s,split=sp,subset=label,n=len(slice_),**v,gains=gains,losses=losses,second_both=sum(r['original_slot']==r['modified_slot']==2 for r in slice_)))
 return out
pairs=[paired(m,s,q,scores[m,s,q,'nfe48'],scores[m,s,q,'rotate']) for m,s in itertools.product(M,S)for q in test]
table('rotation_pairs',pairs);opts=summarize(pairs);table('rotation_summary',opts)
table('diffusion_swaps',[r for r in pairs if r['skill']==diff])
assert [r['changed_content']for r in opts if r['subset']=='diffusion']==[0,0,0,1,3,9]
assert [r['changed_content']for r in opts if r['subset']=='binary']==[60,39,51,54,65,50]
assert opts[-1]['second_both']==9
summary=dict(top=top,skills={t:by[t]for t in top},scope=contrib,groups=split,rotation=opts,formal_second=[7,2],replay=None)
# A second device contributes only after all six matched runs pass verification.
if (D/'receipt.json').is_file():
 rc=load(D/'receipt.json');pr=load(D/'protocol.json')
 assert rc['version']==pr['version']=='orders-v1' and rc['protocol']==sha((D/'protocol.json').read_bytes()) and rc['sha256']==sha((D/'replay.jsonl.gz').read_bytes())
 wanted=[*test,*[q for q in qs['dev'] if nopt(q)==2]]
 assert len(wanted)==len(set(wanted))==2482
 assert rc['protocol']=='303ce058bd49da64bebfcf4d13d588350d37cf0fcad939203a8cdad77b614c7b' and pr['calls']==[48,48]
 indexes={q:i for i,q in enumerate(wanted)}
 rp=[];seen=set()
 with gzip.open(D/'replay.jsonl.gz','rt') as f:
  for line in f:
   x=json.loads(line);q=x['q'];m=x['m'];s=x['s'];idx=list(range(nopt(q)))
   assert (m,s,q) not in seen and pr['models'][f'{m}-{s}']==dict(step=fits[m,s][0],weights=fits[m,s][1])
   assert x['id']==q and x['index']==indexes[q] and x['first']==(indexes[q]+S.index(s))%2 and len(x['logits'])==len(x['guess'])==2
   assert x['group']==meta[q]['image_group'] and x['split']==meta[q]['split'] and x['gold']==y(q) and x['calls']==[48,48] and x['protocol']==rc['protocol']
   assert x['order']==idx[::-1] and x['weight']==fits[m,s][1] and x['step']==fits[m,s][0] and x['device']=='RTX 5090'
   seen.add((m,s,q));a,b=x['guess']
   check(a,x['logits'][0],idx);check(b,x['logits'][1],idx)
   rp.append(paired(m,s,q,(a,a),(b,idx[::-1][b])))
 assert len(seen)==rc['pairs']==14892 and seen==set(itertools.product(M,S,wanted))
 table('reversal_pairs',rp);summary['replay']=summarize(rp);table('reversal_summary',summary['replay'])
else:
 assert not any((D/f).exists() for f in ('replay.jsonl.gz','protocol.json','reversal_pairs.csv','reversal_summary.csv','reversal_outcomes.csv','reversal_intervals.csv','reversal_validation.csv'))
sys.path.insert(0,str(D))
from robustness import analyze
summary['order_analysis']=analyze(pairs,rp if summary['replay'] is not None else None,meta,top,table)
from option_counts import counts
opt=summary['order_analysis']
opt['by_options']={'rotation':counts(pairs,meta,'rotation',table,opt['rotation']), 'reversal':None}
if summary['replay'] is not None:
 opt['by_options']['reversal']=counts(rp,meta,'reversal',table,opt['reversal'])
else:
 assert not list(D.glob('reversal*'))
from template_order import compute
opt['template_checks']={'rotation':compute(pairs,meta,'rotation',table,rows,opt['by_options']['rotation']),'reversal':None}
if summary['replay'] is not None:
 opt['template_checks']['reversal']=compute(rp,meta,'reversal',table,rows,opt['by_options']['reversal'])
print('PASS: template strata, linked intervals, static magnetic pairs and unique training modes')
print('PASS: option counts, 115 skills, joint denominators, image and linked-template intervals')
print('PASS: paired order outcomes, 10000 image-group draws and shared-correct denominators')
write('summary.json',enc(summary)+b'\n')
if not sys.argv[1:]:assert load(E/'results.json')['seed42']==summary
print('PASS: 115 skills, 6051 held-out comparisons, 18 diffusion items, 24204 verified order predictions, 677 binary items per fit, second device:',bool(summary['replay']))
