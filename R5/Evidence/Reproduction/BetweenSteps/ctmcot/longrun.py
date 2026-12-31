"""Single-GPU durable version of the packaged training loop. No change to the solver, loss, update schedule or sampler."""
import json,os,random,hashlib,math,sys,time,datetime,signal,shutil
from pathlib import Path
import torch
from .data import disjoint,load,draw,digest
from .records import read,write,parameters,manifest,stamp,restore,save_checkpoint
from .model import CTMCoT
from .train import optimizer,schedule
from .evaluate import metrics,predict,sync
ROOT=Path(os.environ['ROOT'])
ATT=Path(os.environ['RUN_ATTEMPT'])
ctl=ROOT/'control'
stopping=False
def signal_pause(*args):
    global stopping
    stopping=True
signal.signal(signal.SIGTERM,signal_pause)
signal.signal(signal.SIGINT,signal_pause)
def requested():
    return stopping or (ctl/'PAUSE').exists() or (ctl/'YIELD').exists()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(p,obj):
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
def event(kind,**values):
    v=dict(utc=utc(),kind=kind,**values)
    log(ATT/'events.jsonl',v)
    write(ATT/'current.json',v)
    print(json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def paused(reason,**values):
    event('paused',reason=reason,**values)
    raise SystemExit(75)
def sync_save(d,m,o,state):
    if d.exists():raise RuntimeError('existing checkpoint '+str(d))
    scratch=d.with_name('.'+d.name+'.partial')
    if scratch.exists():scratch.rename(ATT/('orphan-'+d.name))
    save_checkpoint(d,m,o,state)
    for p in d.iterdir():
        with p.open('rb') as f:os.fsync(f.fileno())
    for path in (d,d.parent):
        fd=os.open(path,os.O_RDONLY);os.fsync(fd);os.close(fd)
    event('checkpoint',step=state['step'],path=str(d),pending=state['pending_dev'])
def match(path,value):
    if path.exists():
        if read(path)!=value:raise RuntimeError('manifest changed '+str(path))
    else:write(path,value)
def recover_rows(p):
    if not p.exists():return []
    content=p.read_bytes()
    if content and not content.endswith(b'\n'):
        shutil.copy2(p,ATT/('interrupted-'+p.name))
        content=content[:content.rfind(b'\n')+1]
        tmp=p.with_suffix('.recovery');tmp.write_bytes(content);os.replace(tmp,p)
    return [json.loads(t) for t in content.splitlines()]
def evaluate_rows(m,rows,key,p,mode,step):
    values=recover_rows(p)
    if len(values)>len(rows):raise RuntimeError('extra predictions')
    for r,v in zip(rows,values):
        assert v["carry_scores"] is m.cfg.carry_scores
        assert (v['id'],v['answer'],v['group'],v['seed'],v['method'],v['checkpoint'])==(r['id'],r['answer'],r['group'],m.cfg.seed,m.cfg.method,key)
    event(mode,step=step,items=len(values),total=len(rows))
    for i in range(len(values),len(rows)):
        if requested():paused(mode,step=step,items=i)
        v=predict(m,[rows[i]],key)[0]
        v.update(carry_scores=m.cfg.carry_scores,field_scores=m.dynamics.last_scores,temperature_calls=m.dynamics.last_temperatures)
        assert v['field_scores']==v['temperature_calls']==m.dynamics.last_nfe==48 and v['extra_score_calls']==0 and v['accepted']==12 and v['rejected']==0
        if v['nfe']!=48 or v['restart_nfe']!=0 or not isinstance(v['correct'],bool):raise RuntimeError('invalid prediction')
        log(p,v);values.append(v)
        if (i+1)%25==0:event(mode,step=step,items=i+1,total=len(rows))
    return values
def check_gpu(device):
    assert device.type=='cuda' and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(including_emulation=False)
    prop=torch.cuda.get_device_properties(device)
    assert str(prop.uuid).removeprefix('GPU-')==os.environ['EXPECTED_CARD'].removeprefix('GPU-') and os.environ['EXPECTED_GPU'] in prop.name
    torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    event('device',name=prop.name,uuid=str(prop.uuid),free_total_bytes=torch.cuda.mem_get_info(device))
def init_digest(model):
    h=hashlib.sha256()
    for n,p in parameters(model).items():
        h.update(n.encode()+b'\x00');h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def train(c,train_path,dev_path,out,device,*,allow=False,resume=None,save_every=50,stop_after=None):
    assert not allow and not stop_after and not resume and c.backend=='hf' and c.batch==64 and c.recompute and c.stages==[1000]*3
    assert c.seed in (13,21,42) and (c.method,c.steps) in [('rk4',12)] and c.diffusion==0.1 and c.tau_floor==0.05 and c.score_init=='zero' and type(c.carry_scores)==bool and save_every==50
    rows=load(train_path);dev=load(dev_path);disjoint(rows,dev)
    assert len(rows)==4726 and len(dev)==1719
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    if requested():paused('before loading')
    check_gpu(device)
    torch.manual_seed(c.seed);random.seed(c.seed)
    info=manifest(c,device,{'train':train_path,'dev':dev_path})
    info.update(world_size=1,train=stamp(rows),dev=stamp(dev))
    model=CTMCoT(c,device,False);opt=optimizer(model)
    assert model.backbone.width==3584 and model.backbone.visual_width==1024 and next(model.backbone.lm.parameters()).dtype==torch.bfloat16
    info.update(trainable_names=list(parameters(model)),total_parameters=sum(p.numel() for p in model.parameters()),initial_sha256=init_digest(model))
    assert info["initial_sha256"]==os.environ['EXPECTED_INIT'] and info['total_parameters']==7948528656
    assert sum(p.numel() for p in parameters(model).values())==29732368
    assert info['train']['association']==os.environ['TRAIN_ASSOC'] and info['dev']['association']==os.environ['DEV_ASSOC']
    match(out/'manifest.json',info)
    other=out.parent/(('discrete' if c.method=='rk4' else 'rk4')+'-'+str(c.seed))/'manifest.json'
    if other.exists():assert info['initial_sha256']==read(other)['initial_sha256']
    event('loaded',initial_sha256=info['initial_sha256'],allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))
    base={k:info[k] for k in ('inputs','sources','train','dev','world_size','initial_sha256')}
    dirs=[p.parent for kind in ('step','pending') for p in out.glob(kind+'-*/checkpoint.json')]
    latest=max(dirs,key=lambda p:(int(p.name.split('-')[1]),p.name.startswith('step'))) if dirs else None
    step=0;best=None;chosen=None;pending=False;rec=None;total=sum(c.stages)
    if latest:
        prev=read(latest/'checkpoint.json')
        for k in (*base,'config'):
            if info[k]!=prev[k]:raise ValueError('resume mismatch: '+k)
        restore(model,latest,opt)
        step=prev['step'];best=prev['best'];chosen=prev['selected'];pending=prev['pending_dev'];rec=prev['record']
        assert rec['step']==step==int(opt.state[model.dynamics.slots]['step'])
        assert prev['config']['seed']==c.seed and prev['config']['method']==c.method
        if step==1:
            # Read every tensor back after a genuine process boundary, with no training on the test split.
            from safetensors import safe_open
            pars=parameters(model)
            with safe_open(latest/'model.safetensors',framework='pt',device='cpu') as f:
                assert set(f.keys())==set(pars)
                for n in f.keys():assert torch.equal(f.get_tensor(n),pars[n].detach().cpu())
                parameter_count=len(f.keys())
            with safe_open(latest/'adam.safetensors',framework='pt',device='cpu') as f:
                assert set(f.keys())=={n+'/'+slot for n,p in pars.items() for slot in opt.state.get(p,{})}
                for name in f.keys():
                    n,slot=name.rsplit('/',1)
                    assert torch.equal(f.get_tensor(name),opt.state[pars[n]][slot].detach().cpu())
                optimizer_count=len(f.keys())
            assert optimizer_count>0
            write(out/'resume-check.json',dict(utc=utc(),step=step,restored_in_pid=os.getpid(),parameter_tensors=parameter_count,optimizer_tensors=optimizer_count,weights=prev['weights'],optimizer=prev['optimizer'],all_equal=True))
        event('resumed',step=step,pending=pending,source=str(latest),model_sha256=prev['weights'],adam_sha256=prev['optimizer'])
    journal=out/'updates.jsonl';committed=step-int(pending)
    logged=recover_rows(journal)
    if len(logged)>committed:
        shutil.copy2(journal,ATT/'pre-recovery-updates.jsonl')
        logged=logged[:committed]
        temp=journal.with_suffix('.roll-back')
        temp.write_text(''.join(json.dumps(v,allow_nan=False)+'\n' for v in logged));os.replace(temp,journal)
        event('rolled_back_to_checkpoint',step=committed)
    if not pending and len(logged)==step-1:
        log(journal,rec);logged.append(rec)
    assert len(logged)==committed and all(x['step']==i+1 for i,x in enumerate(logged))
    if len(logged) and not pending and not (out/f'step-{step:06d}/checkpoint.json').exists():raise RuntimeError('missing restore point')
    if chosen is not None:write(out/'best.json',dict(step=chosen,macro_accuracy=best))
    def save(pend):
        dest=out/('%s-%06d'%('pending' if pend else 'step',step))
        if step and not dest.exists():
            sync_save(dest,model,opt,dict(base,step=step,selected=chosen,best=best,pending_dev=pend,record=rec))
    while step<total or pending:
        if not pending:
            if requested():
                save(False);paused('between updates',step=step)
            next_step=step+1;stage=c.stage(next_step)
            model.train();model.stage(stage);schedule(c,opt,next_step);opt.zero_grad(set_to_none=True)
            sync(device);torch.cuda.reset_peak_memory_stats(device)
            tic=time.perf_counter();sums=torch.zeros(3,device=device,dtype=torch.float64)
            model.dynamics.count_training_field_calls=True;model.dynamics.training_field_calls=0
            examples=draw(rows,c.seed,next_step,c.batch)
            event('training',step=next_step,stage=stage,completed=step,micro=0)
            for i,item in enumerate(examples):
                if requested():
                    opt.zero_grad(set_to_none=True);save(False);paused('discard incomplete accumulation',step=step,discarded_micro=i)
                torch.manual_seed(c.seed+next_step*c.batch+i)
                before=model.dynamics.training_field_calls
                loss,calls=model(item,stage)
                after=model.dynamics.training_field_calls
                if (model.dynamics.last_scores,model.dynamics.last_temperatures,model.dynamics.last_nfe)!=(48,48,48):raise ValueError('score budget')
                if after-before!=calls or calls!=48:raise ValueError('unexpected training NFE')
                forward_scores=model.dynamics.last_scores
                (loss/c.batch).backward()
                bwd=model.dynamics.training_field_calls-after
                sums[2]+=bwd;sums[0]+=loss.detach();sums[1]+=calls
                log(ATT/'micro.jsonl',dict(step=next_step,micro=i,id=item['id'],seed=c.seed+next_step*c.batch+i,loss=float(loss.detach()),forward=after-before,scores=forward_scores,backward=bwd))
                if (i+1)%8==0:write(ATT/'current.json',dict(utc=utc(),kind='training',step=next_step,stage=stage,completed=step,micro=i+1))
            model.dynamics.count_training_field_calls=False
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            probe=model.dynamics.slots
            idx=int(probe.grad.detach().abs().flatten().argmax())
            before=float(probe.detach().flatten()[idx]);g=float(probe.grad.detach().flatten()[idx])
            proj=model.dynamics.score_tau
            active=sum(p.numel() for p in model.parameters() if p.grad is not None)
            assert active==(28159504 if stage<2 else 29732368)
            assert all(p.grad is not None for p in proj.parameters())
            tgrad=float(proj.weight.grad.norm());tprev=proj.weight.detach().clone()
            opt.step();sync(device)
            tdelta=float((proj.weight-tprev).norm())
            assert math.isfinite(tgrad) and math.isfinite(tdelta) and (step!=0 or (tgrad>0 and tdelta>0))
            after=float(probe.detach().flatten()[idx]);step=next_step
            assert int(opt.state[probe]['step'])==step and math.isfinite(after)
            rec=dict(step=step,stage=stage,seconds=time.perf_counter()-tic,loss=float(sums[0])/c.batch,forward_calls=int(sums[1]),backward_field_reevaluations=int(sums[2]),rank0_peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),rank0_peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),grad_norm=float(grad),lr={v['kind']:v['lr'] for v in opt.param_groups},active_parameters=sum(p.numel() for p in model.parameters() if p.grad is not None),items=[[r['dataset'],r['id']] for r in examples],probe=dict(parameter='dynamics.slots',idx=idx,before=before,grad=g,after=after,delta=after-before,adam_step=int(opt.state[probe]['step'])),utc=utc(),attempt=str(ATT))
            rec.update(attention_scores=3072,temperature_grad=tgrad,temperature_delta=tdelta,history=c.carry_scores,extra_scores=0)
            assert math.isfinite(rec['loss']) and rec['forward_calls']==3072
            pending=stage==2 and ((step-sum(c.stages[:2]))%c.eval_every==0 or step==total)
            if pending:save(True)
        validation=pending
        if pending:
            panel=evaluate_rows(model,dev,f'step-{step:06d}',out/f'dev-{step:06d}.jsonl','validation',step)
            score=metrics(panel);rec['dev']=score
            if best is None or score['macro_accuracy']>best:best=score['macro_accuracy'];chosen=step
            pending=False
        if validation or step==1 or step==total or step%save_every==0 or requested():save(False)
        if chosen==step:write(out/'best.json',dict(step=chosen,macro_accuracy=best))
        log(journal,rec)
        log(ATT/'updates.jsonl',rec)
        event('updated',step=step,loss=rec['loss'],grad_norm=rec['grad_norm'],best_step=chosen)
        if step==1:
            event('first_step_reload',step=step)
            raise SystemExit(76)
    assert chosen is not None and len(recover_rows(journal))==total
    result=dict(last_step=step,selected=chosen,best_dev=best)
    write(out/'trained.json',result)
    return result
def test_model(folder,data,out,device):
    from .config import Config
    saved_path=Path(folder)/('step-%06d'%read(Path(folder)/'best.json')['step'])
    saved=read(saved_path/'checkpoint.json')
    c=Config(**saved['config']);rows=load(data);ids=stamp(rows)
    assert len(rows)==2017 and not (set(ids['identities']) & set(saved['train']['identities']+saved['dev']['identities']))
    assert ids['association']==os.environ['TEST_ASSOC']
    if requested():paused('before test')
    check_gpu(device)
    model=CTMCoT(c,device,False);restore(model,saved_path);model.stage(2)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    info=manifest(c,device,{'data':data})
    info.update(split='report',checkpoint=saved['weights'],source_config=saved['config'],training_inputs=saved['inputs'],training_sources=saved['sources'],stimulus_hash=ids['association'],trace='none',scoring='choice index or casefolded whitespace-normalized exact match')
    assert info['sources']==saved['sources']
    match(out/'manifest.json',info)
    pred=evaluate_rows(model,rows,saved['weights'],out/'predictions.jsonl','testing',saved['step'])
    errors=out/'errors.jsonl'
    tmp=out/'errors.tmp';tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in pred if r['correct'] is False));os.replace(tmp,errors)
    result=metrics(pred)
    assert result['labeled']==result['n']==2017
    write(out/'metrics.json',result)
    event('tested',items=len(pred),checkpoint=saved['weights'])
    return result
