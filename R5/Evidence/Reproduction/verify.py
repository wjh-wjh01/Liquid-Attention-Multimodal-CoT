"""Offline verification of the additions to this revision. Python 3.10+."""
from pathlib import Path as P
import csv,hashlib,json,statistics as st,collections as C,math
D=P(__file__).resolve().parent;E=D.parent
if not __debug__:raise RuntimeError('Run without -O')
def read(n):return json.loads((E/n).read_bytes())
def rows(n):
 with (E/n).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def sha(n):return hashlib.sha256(n.read_bytes()).hexdigest()
for line in (D/'sources.sha256').read_text().splitlines():
 h,n=line.split('  ',1);assert sha(D/n)==h,n
for n in ['dynamics.py','longrun.py']:assert sha(D/'Instant/ctmcot'/n)==sha(E/'Instant'/n)
v=read('Reproduction/Multi/formal.json')
for k,x in v.items():
 m=x['metadata'];assert m['execution']['arm']=='short' and x['config']['thoughts']==10
 for n in ['engine.py','multi.py','ctdata.py','protocol.py']:assert sha(D/'Multi'/n)==m['code'][n]
 assert m['execution']['decision_sha256']==hashlib.sha256(json.dumps(read('Reproduction/Multi/authorization.json'),ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 assert len(x['attention_shapes'])==12 and x['initial_trainable']==85826048
assert v['42']['run_id']==read('multi-trajectory-link.json')['formal_step']['run_id']
x=rows('errors.csv');assert len(x)==2024 and len({(r['method'],r['seed'],r['question_id'])for r in x})==2024
assert sorted(C.Counter(z['method']for z in x).values())==[655,675,694]
assert len({r['question_id']for r in x if r['method'] in ('rk4','discrete')})==426
q=rows('Exploratory/switch_events.csv')
def filterme(mode):
 a=[r for r in q if r['cut']=='24'and r['method']=='rk4'and r['mode']==mode and r['old_correct_B']=='0']
 d={(r['seed'],r['id'],r['to']):r['correct_B']for r in a};assert len(d)==len(a)==487;return d
a=filterme('carry');b=filterme('reset');assert a.keys()==b.keys()
assert C.Counter(a[k]+b[k]for k in a)=={'11':408,'10':3,'01':3,'00':73}
assert {r['extra_score_calls']for r in q if r['method']=='rk4'and r['mode']=='instant'}=={'6'}
p=next(r for r in rows('Exploratory/switch-denominators.csv')if r['A']=='rk4_carry'and r['B']=='rk4_reset'and r['metric']=='correction_B'and r['cut']=='24')
assert [round(float(p[k])*100,2)for k in ['estimate','low','high']]==[0,-.79,.87]
print('Switch after 24 calls: 408 shared corrections, 3 each alone, 73 neither. 2024 errors across nine formal fits.')
vv=[r for r in rows('Visual/eligible_items.csv')if r['scope']=='magnetic'];assert len(vv)==53
pairs=C.defaultdict(list)
for r in vv:
 if r['pair']:pairs[r['pair']].append(r['id'])
assert len(pairs)==21 and all(len(k)==2 for k in pairs.values())
for typ,expected in [('rotation',[(63,21,52),(55,13,42)]),('reversal',[(61,19,50),(56,13,42)])]:
 v=rows('Seed42/'+typ+'_pairs.csv')
 for m,y in zip(('rk4','discrete'),expected):
  a={(r['question_id'],r['seed']):r for r in v if r['split']=='test'and r['method']==m};assert len(a)==6051
  def good(i,s,keys=('before','after')):return all(a[i,s][k]=='1'for k in keys)
  seeds=['13','21','42'];k=sum(all(good(i,s,['after'])for i in u)for u in pairs.values()for s in seeds)
  t=sum(all(good(i,s)for i in u for s in seeds)for u in pairs.values())
  l=sum(all(good(r['id'],s)for s in seeds)for r in vv)
  assert (k,t,l)==y,(typ,m,k,t,l);print(typ,m,k,t,l)
g=rows('../data/analysis/query_results/metrics.csv')
for d in '123':
 scores=[st.mean(float(a['exact_pct'])for a in g if a['degree']==d and a['hop']=='4'and a['control']==k)for k in ('state','shift','sign')]
 print('Hop 4, degree',d,*scores)
s=[a['seconds']/3600 for a in read('Instant/sources.json')]
assert [round(v,2)for v in s+[st.mean(s),st.stdev(s)]]==[14.02,15.39,13.27,14.23,1.08]
v=rows('Reproduction/device-repeats.csv');assert len(v)==33 and len({r['i']for r in v})==33
assert [sum(int(a[k])for a in v)for k in ('rows','different','correct23_only','correct56_only')]==[54604,606,245,266]
assert read('Language/summary.json')['observations']==134028
print('Verified source mapping, Multi formal policy, readout, timing and device repeat totals. No model loaded.')
