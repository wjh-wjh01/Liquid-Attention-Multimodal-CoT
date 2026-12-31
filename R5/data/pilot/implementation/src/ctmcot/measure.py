"""Non-invasive observations for one process and one real optimizer update."""
import collections, hashlib, json, os, sys, time, math, weakref
from pathlib import Path
import torch
from .records import write, parameters
state={}
def record(name,data):
    write(state['out']/name,data)
def snapshot(device):
    torch.cuda.synchronize(device)
    a=torch.cuda.max_memory_allocated(device)
    r=torch.cuda.max_memory_reserved(device)
    return dict(allocated_bytes=a,reserved_bytes=r,allocated_MiB=a/2**20,reserved_MiB=r/2**20)
def begin(out,c,device,info):
    assert c.backend=='hf' and device.type=='cuda' and c.method in ('rk4','discrete')
    assert info['world_size']==1 and torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(device)
    assert str(prop.uuid).removeprefix('GPU-')=='f42e7728-2de0-c3c3-7d3c-4b1f2299528e'
    state.update(out=out,device=device,method=c.method,trajectories=[],history=[],in_forward=False)
    record('preload.json',dict(pid=os.getpid(),python=sys.executable,argv=sys.argv,uuid=str(prop.uuid),info=info,free_total_bytes=torch.cuda.mem_get_info(device)))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    print('START LOAD',c.method,os.getpid(),flush=True)
def check_load(label,m,info):
    rec=dict(model_class=type(m).__name__,dtype=str(next(m.parameters()).dtype),params=sum(p.numel() for p in m.parameters()),load_info=info,model_config=m.config.to_dict())
    record('loading-'+label+'.json',json.loads(json.dumps(rec,default=str)))
    assert not any(info.get(k) for k in ['missing_keys','mismatched_keys','error_msgs']),label
    if label=='qwen':
        assert rec['params']>7_000_000_000 and m.config.hidden_size==3584 and not info['unexpected_keys']
    else:
        assert m.config.hidden_size==1024 and m.config.patch_size==14
        assert not any(k.startswith('vision_model.') and not k.endswith('position_ids') for k in info['unexpected_keys'])
    assert next(m.parameters()).dtype==torch.bfloat16
    print('LOADED',label,rec['model_class'],rec['params'],rec['dtype'],flush=True)
def init(model,opt,stage):
    assert stage==0 and not opt.state
    active={};h=hashlib.sha256();data={}
    for n,p in model.named_parameters():
        data[n]=dict(dtype=str(p.dtype),shape=list(p.shape),requires_grad=p.requires_grad,device=str(p.device))
        if p.requires_grad:active[n]=p.numel()
        if p.requires_grad or 'lora_' in n:
            h.update(n.encode()+b'\x00')
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    assert not any(n.startswith('backbone.vision') for n in active)
    assert all('lora_' in n for n in active if n.startswith('backbone.lm.'))
    record('parameters.json',data)
    groups=[{k:v for k,v in g.items() if k!='params'} for g in opt.param_groups]
    record('initial.json',dict(trainables_and_all_lora_sha256=h.hexdigest(),active_names=active,active_count=sum(active.values()),
        optimizer=type(opt).__name__,groups=groups,stage=stage,vision_active=model.backbone.vision_active,
        lm_checkpointing=model.backbone.lm.is_gradient_checkpointing,solver_recompute=model.cfg.recompute,amp_scaler=False,
        microbatch=1,accumulate=model.cfg.batch,seed=model.cfg.seed,initial_optimizer_state_count=len(opt.state)))
    state['load']=snapshot(state['device'])
    record('load_peak.json',state['load'])
    print('LOAD PEAK',state['load'],flush=True)
def start_sample(i,item,seed):
    state.update(i=i,ident=item["id"],image_hashes=item['_hashes'],seed=seed,history=[],prev=None,in_forward=True)
def emitted(i,s):
    if not state.get('in_forward') or state['method']!='discrete':return
    state['prev']=(i,weakref.ref(s),s.data_ptr(),s._version)
def read_history(t,s,u,history):
    if not state.get('in_forward') or state['method']!='discrete':return
    prev=state['prev']; idx=len(state['history'])
    same=bool(prev and prev[0]==idx-1 and prev[1]() is s and prev[2]==s.data_ptr() and prev[3]==s._version)
    row=dict(step=idx+1,t=t,read_persistent=history,prev_output_identical_unmodified=same if idx else None)
    if state['i']==0:
        with torch.no_grad():
            row.update(score_abs_max=float(s.detach().abs().max()),context_abs_max=float(u.detach().abs().max()))
    state['history'].append(row)
def end_forward():
    state.update(in_forward=False,prev=None)
def add(name,row):
    with (state['out']/name).open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
def finish_sample(loss,solver,before,after,now):
    x=dict(index=state['i'],id=state['ident'],image_sha256=state['image_hashes'],seed=state['seed'],loss=float(loss.detach()),
           forward_entries=after-before,solver_nfe=solver,backward_reentries=now-after,combined_entries=now-before)
    if state['method']=='discrete':
        rows=state['history']
        x['persistent_reads']=sum(r['read_persistent'] for r in rows)
        x['verified_transitions']=sum(r['prev_output_identical_unmodified'] is True for r in rows)
        add('attention-history.jsonl',dict(index=state['i'],id=state['ident'],reads=rows))
    add('trajectories.jsonl',x)
    state['trajectories'].append(x)
    print('MICRO',x['index'],x['id'],x['loss'],x['forward_entries'],x['backward_reentries'],flush=True)
def before_update(model,opt,grad):
    p=model.dynamics.slots
    assert torch.isfinite(grad).item() and p.grad is not None
    assert len(state['trajectories'])==model.cfg.batch
    assert all(math.isfinite(x['loss']) for x in state['trajectories'])
    idx=int(p.grad.detach().abs().flatten().argmax())
    state['probe']=dict(parameter='dynamics.slots',flat_index=idx,before=float(p.detach().flatten()[idx]),grad_after_clip=float(p.grad.detach().flatten()[idx]),grad_norm_before_clip=float(grad),optimizer_state_before=len(opt.state))
    record('before-update.json',state['probe'])
def finish(model,opt):
    peak=snapshot(state['device'])
    record('peaks.json',dict(load=state['load'],optimizer=peak,whole={k:max(v,state['load'][k]) for k,v in peak.items()}))
    p=model.dynamics.slots
    q=state['probe']
    q['after']=float(p.detach().flatten()[q['flat_index']])
    q['delta']=q['after']-q['before']
    q['adam_step']=int(opt.state[p]['step'])
    steps=collections.Counter(int(s['step']) for s in opt.state.values() if 'step' in s)
    q.update(adam_step_histogram=steps,skipped=q['adam_step']!=1 or q['delta']==0,finite_loss_and_grad=True,uses_grad_scaler=False)
    record('parameter-update.json',q)
    assert not q['skipped'] and math.isfinite(q['delta']) and set(steps)=={1}
    rows=state['trajectories']
    counts={k:sum(r[k] for r in rows) for k in ('forward_entries','backward_reentries','combined_entries')}
    record('counts.json',dict(entry='Dynamics.forward.field',microbatch=1,trajectories=len(rows),optimizer_updates=1,design_per_forward=48,
        observations=counts,actual_cumulative=model.dynamics.training_field_calls,
        forward_histogram=collections.Counter(r['forward_entries'] for r in rows),backward_histogram=collections.Counter(r['backward_reentries'] for r in rows),
        verified_transitions=sum(r['verified_transitions'] for r in rows) if state['method']=='discrete' else None))
    assert counts['combined_entries']==model.dynamics.training_field_calls
    print('UPDATED',q,'PEAK',peak,flush=True)
