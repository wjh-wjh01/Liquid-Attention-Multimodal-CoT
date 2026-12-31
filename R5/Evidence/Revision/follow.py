"""Reconstruct the decisions and the common-trial analysis from the six journals."""
import sys,csv,gzip,json
if not __debug__:raise RuntimeError("Run without -O")
from collections import Counter,defaultdict
from pathlib import Path as P
import numpy as np
E=P(sys.argv[1]).resolve()/'Evidence';X=E/'Revision';V=E/'Visual'
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
Q={r['question_id']:r for r in read(E/'Subgroups/membership.csv') if r['split']=='test'}
ev={(r['model'],int(r['seed']),r['old_id'],r['new_id']):r for r in read(X/'results/switch_events.csv')}
D={};calls=range(28,49,4);seeds=[13,21,42]
for m in ['rk4','discrete']:
 d=[]
 for seed in seeds:
  for line in gzip.open(V/f'{m}-{seed}-switch.jsonl.gz','rt'):
   j=json.loads(line);x,y=j['id'],j['to'];a,b=j['answer_A'],j['answer_B']
   assert a!=b and Q[x]['template_id']==Q[y]['template_id'] and Q[x]['image_group']!=Q[y]['image_group']
   u,v=j['traces'][:2];assert u['cut']==v['cut']==24 and u['mode']=='carry'and v['mode']=='reset'and u['initial']==v['initial']
   p=u['initial']['prediction']
   assert a==int(Q[x]['gold'])and b==int(Q[y]['gold'])
   assert p==int(np.argmax(u['initial']['choice_log_likelihoods'])) and u['initial']['nfe']==24
   rec=dict(seed=seed,id=x,to=y,pair=j['pair'],template=j['template'],skill=Q[y]['skill'],a=a,b=b,p=p,known=int(Q[y]['train_count'])>0,eligible=p!=b)
   for mode,arm in [('c',u),('r',v)]:
    seq=arm['after'];assert [z['nfe']for z in seq]==list(calls)
    assert all(np.argmax(z['choice_log_likelihoods'])==z['prediction']for z in seq)
    rec[mode]=np.array([z['prediction']for z in seq])
    if p!=b:
     assert [int(ev[m,seed,x,y][arm['mode']+'_'+str(t)])for t in calls]==[int(z['prediction']==b) for z in seq]
   d.append(rec)
 assert len(d)==558
 D[m]=d
def diff(z):return int(z['c'][0]==z['b'])-int(z['r'][0]==z['b']),int(z['c'][-1]==z['b'])-int(z['r'][-1]==z['b'])
def stats(g):
 tags=sorted(set(z['template']for z in D['rk4']));assert len(tags)==57
 mat=np.zeros((57,len(g[0][1])+1))
 for k,a in g:mat[tags.index(k)]+=np.array([1,*a])
 boot=np.random.default_rng(728).integers(0,57,size=(10000,57));r=mat[boot].sum(1);assert r[:,0].min()>0
 return np.column_stack([100*mat.sum(0)[1:]/len(g),np.percentile(100*r[:,1:]/r[:,0:1],[2.5,97.5],axis=0).T])
def describe(z):
 x,y=diff(z)
 return x,y,y-x,int(z['c'][0]==z['a'])-int(z['r'][0]==z['a']),int(z['c'][0]==z['p'])-int(z['r'][0]==z['p'])
stats1={}
for m,t in D.items():
 for short,fn in [('eligible',lambda z:z['eligible']),('all',lambda z:True),('old',lambda z:z['a']==z['p'])]:
  g=[(z['template'],describe(z))for z in t if fn(z)];stats1[m,short]=len(g),stats(g)
d0,d1=[{(z['seed'],z['id'],z['to']):z for z in t if z['eligible']}for t in D.values()]
assert len(d0)==487 and len(d1)==479
g=[]
for k in sorted(d0.keys()&d1.keys()):
 r=d0[k];d=d1[k];assert r['template']==d['template']and r['b']==d['b']
 x,y=diff(r);v,w=diff(d)
 g.append((r['template'],[x-v,y-w,y-x-(w-v),int(r['c'][-1]==r['b'])-int(d['c'][-1]==d['b']),int(r['r'][-1]==r['b'])-int(d['r'][-1]==d['b'])]))
assert len(g)==443
stats2=stats(g)
out=P(sys.argv[2]);out.mkdir(exist_ok=False)
def key(z):return z['seed'],z['id'],z['to']
def right(z,arm,i):return int(z[arm][i]==z['b'])
def state(z,i):return (1-right(z,'c',i))*2+(1-right(z,'r',i))
def counts(t):
 flow=np.zeros((4,4),int)
 for z in t:flow[state(z,0),state(z,-1)]+=1
 g=[z for z in t if state(z,0)==2]
 return dict(n=len(t),flow=flow.tolist(),repeat=[sum(int(z[k][0]==z['p'])for z in t)for k in 'cr'],
  totals=[[sum(right(z,k,i)for z in t)for i in range(6)]for k in 'cr'],
  gains_losses=[[sum(1 for z in t if right(z,k,0)==j and right(z,k,-1)!=j)for j in (0,1)]for k in 'cr'],
  reset_only=dict(n=len(g),templates=len(set(z['template']for z in g)),targets=len(set(z['to']for z in g)),
   repeated=sum(int(z['c'][0]==z['p'])for z in g),repeated_old_key=sum(int(z['c'][0]==z['p']==z['a'])for z in g),
   carry_correct=[sum(right(z,'c',i)for z in g)for i in range(6)]))
def common(k,s):
 u=[(right(d0[i],k,-1),right(d1[i],k,-1))for i in shared if not s or i[0]==s]
 return [len(u),sum(a for a,b in u),sum(b for a,b in u),u.count((1,0)),u.count((0,1)),u.count((1,1)),u.count((0,0))]
shared=sorted(set(d0)&set(d1));assert len(shared)==443
allkeys=[set(map(key,D[m]))for m in D];assert allkeys[0]==allkeys[1] and len(allkeys[0])==558
assert all((s,y,x)in allkeys[0]for s,x,y in allkeys[0])
assert all(len(set(z['pair']for z in t))==93 for t in D.values())
with (out/'choices.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['method','seed','old_id','new_id','pair','template','old_key','new_key','choice_24','miss','shared_miss',*[k+'_'+str(i)for k in ['carry','reset']for i in calls]])
 for m,t in D.items():
  for z in t:w.writerow([m,*key(z),z['pair'],z['template'],z['a'],z['b'],z['p'],int(z['eligible']),int(key(z)in shared),*z['c'],*z['r']])
report={}
for m,t in D.items():
 e=[z for z in t if z['eligible']]
 report[m]={str(s):counts([z for z in e if z['seed']==s]) for s in seeds}
 for name,rows in [('eligible',e),('all',t),('old',[z for z in t if z['p']==z['a']])]:
  n,a=stats1[m,name];assert n==len(rows)
  report[m][name]=dict(**counts(rows),paired_pp=a.round(6).tolist())
report['matched']={k:{str(s):common(k,s) for s in [*seeds,'']} for k in 'cr'}
report['matched']['paired_pp']=stats2.round(6).tolist()
q=report['rk4']['eligible']
assert q['flow']==[[253,0,0,0],[7,1,0,4],[134,1,3,4],[14,1,0,65]]
assert q['repeat']==[195,73] and q['gains_losses']==[[150,4],[21,5]]
assert q['reset_only']==dict(n=142,templates=48,targets=100,repeated=124,repeated_old_key=119,carry_correct=[0,111,125,131,134,135])
assert common('c','')==[443,390,379,30,19,360,34]and common('r','')==[443,390,379,32,21,358,32]
assert stats2[-2:].round(2).tolist()==[[2.48,-.23,5.14],[2.48,-.71,5.58]]
(out/'transitions.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
print('Paired choices verified for 1,116 trial records and 443 shared initial misses.')
