"""An explicit new formal execution choice. The original test verdict is immutable."""
from pathlib import Path as P
import json,hashlib,math
D=P(__file__).resolve().parent
ORIGIN=dict(version='activation-v1',arm='baseline',decision_sha256='98326eebedab7b0059a3ecec0698cabda3dbe6e5a1f03fd919a9e043b885995a')
ROOT_SHA='429b739f16a408380736db549541992911254f34dd3bf12a97df47459f736ba9'
PRIOR='86534786365e94af1d8331ea0a4f0484092696cb164001c714de6f2fdcb2cd8a'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while chunk:=f.read(1024**2):h.update(chunk)
    return h.hexdigest()
def require(cond,why='invalid execution amendment'):
    if not cond:raise ValueError(why)
def receipt_id(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def approved():
    m=read(D/'authorization.json')
    require(m['arm']=='short' and m['first']=={'13':1,'21':1,'42':1} and m['origin']==ORIGIN)
    require(m['version']=='uniform-short-v2' and m['source']==ROOT_SHA and m['user_selected'] is True)
    require(not m['equivalence_established'] and m['previous_passed'] is False and m['previous_sha256']==PRIOR==sha(D/'prior.json'))
    v=read(D/'prior.json')
    require(not v['passed'] and [k for k,x in v['criteria'].items() if not x['passed']]==['step1_all_gradient_1_minus_cos'])
    require(m['policy']==sha(D/'policy.py') and m['baseline_steps']==100 and m['dev_n']==1719)
    return m
def scheme(m):return dict(version='activation-v1',arm='short',decision_sha256=receipt_id(m))
def convert(meta):
    require(meta['execution']==ORIGIN)
    return dict(meta,execution=scheme(approved()))
def runid(meta,c,seed=42):return receipt_id(dict(seed=seed,metadata=meta,config=c,smoke=False,tiny=False))
def audit(row,origin,m):
    require(origin==ORIGIN and row['seed'] in (13,21,42) and 1<=row['step']<=3000)
    require(row['execution']==scheme(m) and row['amendment']==m['version'] and row['execution_origin']==origin)
    require(row['previous_diagnostic']==PRIOR and row['equivalence_established'] is False)
    r=row['retained']
    require(set(r)=={'prefix','latent','tail'} and all(type(x) is int and x>=0 for x in r.values()) and r['prefix']==0 and r['latent']<=640)
    return True
def instrument(engine,ex,doc):
    original=engine.update
    def update(m,opt,items,step,c,seed,smoke=False):
        require(not smoke and m.execution_id==scheme(doc) and m.execution.arm=='short' and m.safe_call==m.execution.route)
        row=original(m,opt,items,step,c,seed)
        row.update(execution_origin=ORIGIN,amendment=doc['version'],previous_diagnostic=PRIOR,equivalence_established=False)
        audit(row,ORIGIN,doc)
        require(math.isfinite(row['loss']) and row['attention_forward_calls']==10*c['batch'] and len(row['items'])==c['batch'])
        return row
    engine.update=update
def install():
    import engine,execution as ex,protocol as p
    doc=approved()
    require(sha(p.ROOT/'SHA256SUMS')==ROOT_SHA and ex.bound()==ORIGIN)
    require(sha(p.ROOT/'engine.py')=='3a182fc41eb64e295a7ed79015d19b2e9052671526193b86ac6e4aa8f8956d3d' and sha(p.ROOT/'execution.py')=='d0417f8dc439d584ed7211397219da47f027055d94f02192778d6f2db95eb62f')
    require(sha(p.ROOT/'plan.json')=='abf14eeaf1d7436c0ef29014134cf2f1dda522d4d5df8b5d0956d1386624756d')
    instrument(engine,ex,doc)
    print('Formal short v2. Baseline remains a comparison, previous gate failed.',scheme(doc),flush=True)
