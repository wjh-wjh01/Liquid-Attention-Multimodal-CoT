"""Single-GPU paired ScienceQA training. Full model weights are never written."""
import gc
import json,shutil
import math
import os
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from protocol import atomic, dump, lines, schedule, hash_data, digest
from multi import Multi, KEYS
from integrity import guard,model_check,checkpoint_note,checked,readback,now,need,events
from publish import notify

ATTN = 'multimodal_latent_attn.'


def barrier(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def peak(device):
    if torch.device(device).type != 'cuda':
        return None
    return torch.cuda.max_memory_allocated(device)


def reset(device):
    barrier(device)
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


def modules(m):
    # Frozen backbones are immutable external inputs. Include LoRA even while inactive.
    return {k:p for k,p in m.named_parameters()
            if k.startswith((ATTN,'bridge.')) or 'lora_' in k}


def init_optimizer(m):
    groups = {}
    for k,p in modules(m).items():
        kind = 'language' if k.startswith('lm.') else 'vision' if k.startswith('vision.') else 'new'
        groups.setdefault((kind,p.ndim>1),[]).append(p)
    return torch.optim.AdamW([dict(params=ps,kind=kind,weight_decay=0.01 if decay else 0.)
                     for (kind,decay),ps in groups.items()],betas=(0.9,0.999),eps=1e-8,foreach=False)


def rates(opt,c,step):
    out = {}
    for g in opt.param_groups:
        k = g['kind']
        first = sum(c['stages'][:2]) if k=='vision' else 0
        age = max(0,step-first)
        warm = c['warmup']
        scale = age/max(warm,1) if age<=warm else 0.55+0.45*math.cos(
            math.pi*(age-warm)/max(1,sum(c['stages'])-first-warm))
        out[k] = g['lr'] = c['rates'][k]*scale
    return out


def save(path,m,run_id,step,selected,score,opt=None):
    payload = dict(run_id=run_id, step=step, selected=selected, best_dev=score,
                   state={k:v.detach().cpu() for k,v in modules(m).items()})
    if opt is not None:
        payload['optimizer'] = opt.state_dict()
    atomic(path,lambda p:torch.save(payload,p))
    checkpoint_note(path,step,run_id)


def restore(path,m,run_id,opt=None):
    check=checked(path,run_id)
    payload = torch.load(path,map_location='cpu',weights_only=True)
    need(check['step']==payload['step'],'checkpoint step mismatch')
    params = modules(m)
    if payload['run_id']!=run_id or set(payload['state'])!=set(params):
        raise ValueError('Checkpoint or trainable parameter names do not match.')
    if {k[len(ATTN):] for k in params if k.startswith(ATTN)} != KEYS:
        raise ValueError('Incomplete attention parameters.')
    with torch.no_grad():
        for k,v in payload.pop('state').items():
            if params[k].shape!=v.shape or params[k].dtype!=v.dtype or not torch.isfinite(v).all():
                raise ValueError('Invalid tensor '+k)
            params[k].copy_(v)
    if opt is not None:
        opt.load_state_dict(payload.pop('optimizer'))
    return payload


@torch.no_grad()
def score(m,rows,step,seed,split,run_id,out,states=0):
    m.eval()
    # Warm up on the first example without consuming or using its label.
    for _ in range(3):
        m.compute(rows[0])
    output=[]
    before=m.count
    for i,x in enumerate(rows):
        guard(m)
        if m.device.type=='cuda' and i%50==0:
            notify('evaluating',seed=seed,step=step,part=split,items=i,total=len(rows))
        reset(m.device)
        start=time.perf_counter()
        n0=m.count
        a,_,_=m.compute(x)
        barrier(m.device)
        t=(time.perf_counter()-start)*1000
        usage=peak(m.device)
        if not torch.isfinite(a).all():
            raise FloatingPointError(f'Bad candidate scores: {x["id"]}')
        pred=int(a.argmax())
        calls=m.count-n0
        if calls!=m.num_latent_thoughts:
            raise RuntimeError('Missing Multi calls at evaluation')
        output.append(dict(dataset=x['dataset'],id=x['id'],group=x['group'],seed=seed,
               method='mcout_multi',profile=m.cfg['profile'],implementation=m.cfg['attention'],
               checkpoint=step,split=split,prediction=pred,answer=x['answer'],
               correct=pred==x['answer'],choice_log_likelihoods=a.tolist(),
               attention_calls=calls,latency_ms=t,memory_bytes=usage,
               image_sha256=x['_hashes'],run_id=run_id))
    if m.count-before!=len(rows)*m.num_latent_thoughts:
        raise RuntimeError('Unexpected attention invocation count')
    dt=[x['latency_ms'] for x in output]
    metrics=dict(n=len(rows),correct=sum(x['correct'] for x in output),seed=seed,
                 run_id=run_id,step=step,split=split,p50_ms=median(dt),
                 p95_ms=float(np.percentile(dt,95)),attention_calls=m.count-before,
                 peak_allocated_bytes=peak(m.device) if m.device.type=='cpu' else
                    max(x['memory_bytes'] for x in output))
    metrics['accuracy']=metrics['correct']/metrics['n']
    out.mkdir(exist_ok=True,parents=True)
    lines(out/'predictions.jsonl',output)
    metrics['predictions_sha256']=digest(out/'predictions.jsonl')
    if split=='test':
        lines(out/'errors.jsonl',[x for x in output if not x['correct']])
        if states:
            chosen=sorted(rows,key=lambda x:x['id'])[:states]
            before_trace=m.count
            traces=[torch.stack(m.compute(x,keep=True)[2]).numpy() for x in chosen]
            need(m.count-before_trace==len(chosen)*m.num_latent_thoughts,'trace calls')
            need(np.isfinite(np.stack(traces)).all(),'invalid hidden states')
            np.savez_compressed(out/'thoughts.npz',ids=np.array([x['id'] for x in chosen]),
                                thoughts=np.stack(traces))
            metrics['trace_count']=len(chosen)
            metrics['trace_sha256']=digest(out/'thoughts.npz')
            metrics['trace_attention_calls']=m.count-before_trace
    metrics['finished_utc']=now()
    metrics['timing']='Three warmups excluded. Synchronized image load through candidate scores. State export excluded.'
    dump(out/'metrics.json',metrics)
    return metrics


def update(m,opt,items,step,c,seed,smoke=False):
    s=int(step>c['stages'][0])+int(step>sum(c['stages'][:2]))
    if hasattr(m,'execution'):m.execution.clear()
    m.train()
    m.stage(s)
    lr=rates(opt,c,step)
    opt.zero_grad(set_to_none=True)
    ex=schedule(items,seed,step,c['batch'])
    first=seed+step*c['batch']
    total=torch.zeros((),device=m.device)
    reset(m.device)
    tic=time.perf_counter()
    start=m.count
    for i,row in enumerate(ex):
        guard(m)
        if m.device.type=='cuda' and i%16==0:
            notify('smoke' if smoke else 'training',seed=seed,step=step,micro=i)
        torch.manual_seed(first+i)
        loss=m(row,s)
        (loss/c['batch']).backward()
        total+=loss.detach()
    if m.count-start!=len(ex)*m.num_latent_thoughts:
        raise RuntimeError('Training step did not invoke Multi as requested.')
    trainable=[p for p in m.parameters() if p.requires_grad]
    need(bool(torch.isfinite(total)),'nonfinite loss')
    attention=m.multimodal_latent_attn
    need(all(p.grad is not None for p in attention.parameters()),'missing attention gradient')
    att_all=torch.stack([p.grad.detach().float().norm() for p in attention.parameters()]).norm()
    norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
    attention=m.multimodal_latent_attn
    if any(p.grad is None for p in attention.parameters()):
        raise RuntimeError('Disconnected Multi weight')
    att_grad=float(attention.attn.in_proj_weight.grad.norm())
    if not math.isfinite(att_grad) or att_grad<=0:
        raise RuntimeError('Multi in_proj has zero or invalid gradient')
    probe=attention.attn.in_proj_weight.flatten()[:8192]
    old=probe.detach().clone()
    before_all={k:p.detach().cpu().clone() for k,p in attention.named_parameters()} if smoke else None
    opt.step()
    barrier(m.device)
    secs=time.perf_counter()-tic
    change=float((probe.detach()-old).abs().max())
    max_change=max(float((p.detach().cpu()-before_all[k]).abs().max()) for k,p in attention.named_parameters()) if smoke else None
    need(int(opt.state[attention.attn.in_proj_weight]['step'])==step,'AdamW step mismatch')
    need(math.isfinite(float(att_all)) and float(att_all)>0 and math.isfinite(change),'nonfinite update')
    if step==1 and (change<=0 or not math.isfinite(change)):
        raise RuntimeError('First Multi parameter update not detected')
    details={}
    if hasattr(m,'execution'):
        details=dict(execution=m.execution_id,retained=dict(m.execution.calls),budget_GiB=m.execution.budget)
    return dict(**details,seed=seed,step=step,stage=s,loss=float(total)/len(ex),utc=now(),
        attention_full_grad_norm=float(att_all),attention_max_abs_delta=max_change,
        lr=lr,pre_clip_grad_norm=float(norm),attention_grad_norm=att_grad,
        attention_max_abs_delta_first8192=change,attention_forward_calls=m.count-start,
        active_parameters=sum(p.numel() for p in trainable if p.grad is not None),
        seconds=secs,peak_allocated_bytes=peak(m.device),
        peak_reserved_bytes=(torch.cuda.max_memory_reserved(m.device) if m.device.type=='cuda' else None),
        micro_seed_start=first,
        items=[[x['dataset'],x['id']] for x in ex])


def experiment(c,paths,rows,meta,seed,folder,action,resume=False,until=None,
               save_every=10,states=0,device='cuda',tiny=False):
    run_id=hash_data(dict(seed=seed,metadata=meta,config=c,smoke=action=='smoke',tiny=tiny))
    folder=Path(folder)
    last=folder/'last.pt'
    test=folder/'test'
    if (folder/'manifest.json').exists():
        import json
        md=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
        if md['run_id']!=run_id:
            raise ValueError('Config, source or input mismatch. Use a separate output directory.')
        if action!='test' and not resume:
            raise FileExistsError(f'{folder} already exists. Use --resume.')
    elif action=='test':
        raise FileNotFoundError('No trained seed '+str(seed))
    elif folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'Unrecognized directory {folder}')
    if action=='test' and test.is_dir() and not (test/'metrics.json').exists():
        replay=folder/'replayed'/str(time.time_ns())/'test'
        replay.parent.mkdir(parents=True,exist_ok=True)
        test.rename(replay)
    if action=='test' and (test/'metrics.json').exists():
        import json
        a=json.loads((test/'metrics.json').read_text(encoding='utf8'))
        if a['run_id']!=run_id or digest(test/'predictions.jsonl')!=a['predictions_sha256']:
            raise ValueError('Existing test outputs differ')
        print('Already tested',seed,flush=True)
        return a
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    m=Multi(c,*paths,device=device,tiny=tiny)
    if not tiny or 'execution' in meta:
        from execution import attach,headroom
        attach(m,meta,headroom() if m.device.type=='cuda' else None)
    if not tiny:
        model_check(m)
        guard(m,forced=True)
    items=sorted(rows['train'],key=lambda x:x['id'])
    params=modules(m)
    static=dict(run_id=run_id,seed=seed,config=c,metadata=meta,
           smoke=action=='smoke',test_only_fixture=tiny,
           use_coconut=m.use_coconut,use_multimodal_coconut=m.use_multimodal_coconut,
           num_latent_thoughts=m.num_latent_thoughts,params=sum(p.numel() for p in m.parameters()),
           initial_trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
           attention_shapes={k:list(v.shape) for k,v in m.multimodal_latent_attn.state_dict().items()})
    total=sum(c['stages'])
    if action=='test':
        import json
        done=json.loads((folder/'complete.json').read_text(encoding='utf8'))
        if done['run_id']!=run_id or done['step']!=total:
            raise RuntimeError('Training not finished')
        path=folder/done['checkpoint']
        if digest(path)!=done['model_sha256']:
            raise ValueError('Selected checkpoint hash mismatch')
        state=restore(path,m,run_id)
        if state['step']!=done['selected']:
            raise ValueError('Unexpected selection')
        metrics=score(m,rows['test'],state['step'],seed,'test',run_id,test,states)
        print('Formal test',metrics,flush=True)
        return metrics
    if not (folder/'manifest.json').exists():
        static['cache_check']=m.check(items[0])
        static['cache_check_id']=items[0]['id']
        dump(folder/'manifest.json',static)
    if action=='smoke':
        # Isolated optimizer step on a full accumulation window. Never select a model from this run.
        if last.exists():
            raise RuntimeError('Incomplete smoke with saved weights. Preserve it for inspection.')
        opt=init_optimizer(m)
        rec=update(m,opt,items,1,c,seed,smoke=True)
        save(last,m,run_id,1,None,None,opt)
        rec['readback']=readback(m,opt,last,run_id)
        restore(last,m,run_id,opt)
        rec['restore_check']=readback(m,opt,last,run_id)
        rec.update(smoke=True,model_sha256=digest(last),cache_check=m.check(items[0]))
        if not rec['cache_check']['top_choice_agrees']:
            raise RuntimeError('Smoke failed: cached and full-prefix argmax differ after update.')
        dump(folder/'smoke.json',rec)
        print('SMOKE PASS',seed,rec['attention_forward_calls'],rec['peak_allocated_bytes'],flush=True)
        return rec
    opt=init_optimizer(m)
    first=1
    chosen=None
    best=-1.
    if not last.exists() and ((folder/'updates').exists() or (folder/'complete.json').exists()):
        raise FileNotFoundError('Missing latest checkpoint, preserving uncommitted records')
    if last.exists():
        if not resume:
            raise FileExistsError('Use --resume')
        prev=restore(last,m,run_id,opt)
        first=prev['step']+1
        chosen=prev['selected']
        best=prev['best_dev']
        if not tiny:
            events('resume',seed=seed,step=first-1)
        for n in range(1,first):
            if not (folder/'updates'/f'{n:06d}.json').exists():
                raise FileNotFoundError('Missing update at step '+str(n))
        # Preserve interrupted attempts and replay only steps after the checkpoint.
        for f in sorted((folder/'updates').glob('*.json')):
            if int(f.stem)>=first:
                dest=folder/'replayed'/str(time.time_ns())/f.name
                dest.parent.mkdir(exist_ok=True,parents=True)
                f.rename(dest)
        if chosen is not None and not (folder/f'best-{chosen}.pt').exists():
            raise FileNotFoundError('Missing previously selected model')
    end=until or total
    if not 1<=end<=total:
        raise ValueError('Invalid --until')
    for step in range(first,end+1):
        if not tiny:
            for name in (['warmup-dev'] if step==100 else [f'dev-{step}',f'best-{step}.pt',f'best-{step}.json'] if step in c['selection'] else []):
                old=folder/name
                if old.exists():
                    dest=folder/'replayed'/str(time.time_ns())/name
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    old.rename(dest)
        rec=update(m,opt,items,step,c,seed)
        if step==100 and not tiny:
            rec['warmup_dev']=score(m,rows['dev'],step,seed,'warmup_dev',run_id,folder/'warmup-dev')
        validate=step in c['selection']
        if validate:
            dev=score(m,rows['dev'],step,seed,'dev',run_id,folder/f'dev-{step}')
            rec['dev']=dev
            if dev['accuracy']>best:
                chosen=step
                best=dev['accuracy']
                save(folder/f'best-{step}.pt',m,run_id,step,chosen,best)
        rec['selected']=chosen
        dump(folder/'updates'/f'{step:06d}.json',rec)
        if validate or step in (1,100,end) or step%save_every==0:
            save(last,m,run_id,step,chosen,best,opt)
        if not tiny:notify('training',seed=seed,step=step)
        print(f"seed={seed} step={step}/{total} loss={rec['loss']:.4f} "
              f"calls={rec['attention_forward_calls']} sec={rec['seconds']:.1f} best={chosen}",
              flush=True)
    if end==total and first<=total+1:
        if chosen is None:
            raise RuntimeError('No dev-selected checkpoint')
        path=folder/f'best-{chosen}.pt'
        checked(path,run_id)
        done=dict(run_id=run_id,step=total,selected=chosen,best_dev=best,
                  checkpoint=path.name,model_sha256=digest(path))
        dump(folder/'complete.json',done)
        return done
    return dict(last=max(end,first-1),selected=chosen)
