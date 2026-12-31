"""Portable commands for the six persistent ScienceQA fits. Default action is CPU-only."""
import sys,os,csv,json,hashlib,argparse,subprocess,dataclasses,time
from pathlib import Path
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME/'code'))
def need(test,message):
    if not test:raise ValueError(message)
def load(f):return json.loads((HOME/f).read_bytes())
def sha(f):
    with (HOME/f).open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def rows(f):
    with (HOME/f).open(newline='',encoding='utf-8-sig') as h:yield from csv.DictReader(h)
def sources():
    for p,meta in load('source-map.json').items():
        need(sha(p)==meta['distributed_sha256'],p)
        if p.endswith('.py'):compile((HOME/p).read_bytes(),p,'exec')
    policy=load('activation-policy.json')
    need(sha('scripts/ct_activation.py')==policy['source_sha256'],'retention')
    need(policy['base_plan_sha256']==sha('plan.json')==load('checkpoint-policy.json')['base_plan_sha256'],'plan')
    from ctmcot.config import Config
    history=load('receipts/runs.json')
    for task in load('plan.json')['queue']:
        cfg=Config.read(HOME/'config.toml')
        cfg=dataclasses.replace(cfg,**{k:task[k] for k in ('seed','method','steps')})
        need(dataclasses.asdict(cfg)==history[task['name']]['config'],task['name'])
    print('Verified executable sources, both wrappers and all six configurations.',flush=True)
def sample():
    from ctmcot.data import draw
    train=[{'id':r['question_id'],'dataset':'ScienceQA'} for r in rows('splits.csv') if r['split']=='train']
    expected={(r['run'],int(r['step'])):r['draw_sha256'] for r in rows('receipts/steps.csv')}
    need(len(train)==4726 and len(expected)==18000,'journal')
    for seed in (13,21,42):
        for step in range(1,3001):
            vals=[[q['dataset'],q['id']] for q in draw(train,seed,step,64)]
            h=hashlib.sha256((json.dumps(vals,separators=(',',':'))+'\n').encode()).hexdigest()
            need(all(expected[m+'-'+str(seed),step]==h for m in ('rk4','discrete')),str((seed,step)))
    print('The distributed training sampler reproduced all 9,000 paired batches.')
def panel(folder):
    labels={};actual=[]
    from ctmcot.data import load as load_panel
    for role in ('train','dev','test'):
        f=Path(folder)/(role+'.jsonl')
        need(sha(f)==load('input-sources.json')['expected_partitions'][role]['manifest_sha256'],role)
        for r in load_panel(HOME/f):
            key=(r['question'],r.get('context',''),tuple(r['choices']))
            t=labels.setdefault(key,len(labels)+1)
            actual.append((role,r['id'],r['group'],str(t)))
    need(actual==[(r['split'],r['question_id'],r['image_group'],r['template_id']) for r in rows('splits.csv')],'template linkage')
    print('Verified all three partition hashes and all 8,462 template and image assignments.',flush=True)
def main():
    need(__debug__ and sys.version_info[:2]==(3,11),'Use ordinary Python 3.11 without -O')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',nargs='?',default='check',choices=['check','prepare','warmup','interim','train','test','analysis'])
    ap.add_argument('name',nargs='?',choices=[t['name'] for t in load('plan.json')['queue']])
    ap.add_argument('--panel',type=Path,help='optional existing panel to verify in check mode')
    args=ap.parse_args()
    phase=args.action
    need((phase in ['warmup','interim','train','test'])==bool(args.name),'name required only for a single fit')
    need(phase=='check' or args.panel is None,'--panel is for check only')
    sources()
    if phase=='check':
        if args.panel:panel(args.panel.resolve())
        sample();return
    env=dict(os.environ,ROOT=str(HOME),PYTHONPATH=str(HOME/'code'),PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
    def run(*args):
        return subprocess.run([sys.executable,'-B',*args],env=env,cwd=HOME).returncode
    folder=Path('data/panel-01')
    if phase=='prepare':
        env['SCIENCEQA_DIR']=str(Path(env['SCIENCEQA_DIR']).resolve(strict=True))
        env['CUDA_VISIBLE_DEVICES']=''
        (HOME/'data').mkdir(exist_ok=True)
        need(not (HOME/folder).exists(),'choose a new copy for preparation')
        need(run('scripts/prepare.py',str(folder))==0,'preparation')
        panel(folder);return
    panel(folder)
    if phase!='analysis':
        for f,h in load('model-files.json').items():need(sha(f)==h,f)
    for d in ['runs','reports','control']:(HOME/d).mkdir(exist_ok=True)
    name=args.name or 'all'
    attempt=Path('logs')/name/(phase+'-'+str(time.time_ns()))
    (HOME/attempt).mkdir(parents=True)
    env['RUN_ATTEMPT']=str(attempt)
    command='scripts/interim.py' if phase in ('warmup','interim') else 'scripts/job.py'
    rc=run(command,phase,name)
    if rc==75:print('Paused. Check the event record in',attempt,'before resuming.')
    raise SystemExit(rc)
if __name__=='__main__':main()
