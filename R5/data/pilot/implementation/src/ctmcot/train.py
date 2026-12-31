"""Balanced optimizer updates, optional torchrun sharding and tensor-only resume."""

import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

from . import measure
from .data import disjoint, draw, load
from .evaluate import metrics, predict
from .model import CTMCoT
from .records import manifest, parameters, read, resolve, restore, save_checkpoint, stamp, write


def optimizer(model):
    cfg = model.cfg
    groups = {}
    for n, p in parameters(model).items():
        kind = (
            "vision"
            if n.startswith("backbone.vision.")
            else "lm"
            if n.startswith("backbone.lm.")
            else "new"
        )
        groups.setdefault((kind, p.ndim > 1), []).append(p)
    return torch.optim.AdamW(
        [
            dict(params=ps, kind=k, weight_decay=0.01 if decay else 0.0)
            for (k, decay), ps in groups.items()
        ],
        lr=cfg.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def schedule(c, optim, step):
    for group in optim.param_groups:
        kind = group["kind"]
        peak = {"new": c.lr, "lm": c.lr_lm, "vision": c.lr_vision}[kind]
        begin = sum(c.stages[:2]) if kind == "vision" else 0
        age = step - begin
        if age <= c.warmup:
            factor = max(age, 0) / max(c.warmup, 1)
        else:
            factor = 0.55 + 0.45 * math.cos(
                math.pi * (age - c.warmup) / max(1, sum(c.stages) - begin - c.warmup)
            )
        group["lr"] = peak * factor


def reduce_grads(model):
    # Text-only microbatches can leave the vision branch unused on one rank.
    trainable = [p for p in model.parameters() if p.requires_grad]
    used = torch.tensor(
        [p.grad is not None for p in trainable], device=trainable[0].device, dtype=torch.int32
    )
    dist.all_reduce(used)
    for p, active in zip(trainable, used.tolist(), strict=True):
        if active:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad)


def train(
    c, train_path, dev_path, out, device, *, allow=False, resume=None, save_every=0, stop_after=None
):
    if c.method == "adaptive":
        raise ValueError("train RK4 then select adaptive inference on dev")
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0")) if world > 1 else 0
    if c.batch % world:
        raise ValueError("global batch must be divisible by world size")
    if world > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        return run(
            c, train_path, dev_path, out, device, allow, resume, save_every, stop_after, rank, world
        )
    finally:
        if world > 1:
            dist.destroy_process_group()


def run(c, train_path, dev_path, out, device, allow, resume, save_every, stop_after, rank, world):
    rows, dev = load(train_path), load(dev_path)
    disjoint(rows, dev)
    if {r["dataset"] for r in rows} != {r["dataset"] for r in dev}:
        raise ValueError("dev must cover the training sources")
    torch.manual_seed(c.seed)
    random.seed(c.seed)
    out = Path(out)
    if not rank:
        out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    info = manifest(c, device, {"train": train_path, "dev": dev_path})
    info.update(world_size=world, train=stamp(rows), dev=stamp(dev))
    measure.begin(out,c,device,info)
    model = CTMCoT(c, device, allow)
    if world > 1:
        # Synchronize newly initialized tensors even if local caches differ.
        for p in parameters(model).values():
            with torch.no_grad():
                dist.broadcast(p, src=0)
    opt = optimizer(model)
    start = 1
    best = -1.0
    chosen = None
    if resume:
        prev = read(resolve(resume) / "checkpoint.json")
        for k in ("config", "inputs", "train", "dev", "world_size", "sources"):
            if info[k] != prev[k]:
                raise ValueError(f"resume mismatch: {k}")
        restore(model, resume, opt)
        start = prev["step"] + 1
        best = prev["best"]
        chosen = prev["selected"]
        if chosen is not None and not rank:
            import shutil

            src = resolve(resume).parent / f"step-{chosen:06d}"
            shutil.copytree(src, out / src.name)
            write(out / "best.json", dict(step=chosen, macro_accuracy=best))
    total = sum(c.stages)
    if not start <= (stop_after if stop_after is not None else total) <= total:
        raise ValueError("invalid stop or completed run")
    end = stop_after or total
    if not rank:
        info["trainable_names"] = list(parameters(model))
        info["total_parameters"] = sum(p.numel() for p in model.parameters())
        write(out / "manifest.json", info)
    for step in range(start, end + 1):
        stage = c.stage(step)
        model.train()
        model.stage(stage)
        schedule(c, opt, step)
        opt.zero_grad(set_to_none=True)
        measure.init(model,opt,stage)
        tic = time.perf_counter()
        sums = torch.zeros(3, device=device, dtype=torch.float64)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        track_field = c.method in {"rk4", "discrete"}
        model.dynamics.count_training_field_calls = track_field
        model.dynamics.training_field_calls = 0
        examples = draw(rows, c.seed, step, c.batch)
        for i in range(rank, c.batch, world):
            torch.manual_seed(c.seed + step * c.batch + i)
            before = model.dynamics.training_field_calls
            measure.start_sample(i,examples[i],c.seed + step * c.batch + i)
            loss, calls = model(examples[i], stage)
            measure.end_forward()
            after = model.dynamics.training_field_calls
            if track_field and after - before != calls:
                raise RuntimeError("forward field counter disagrees with solver NFE")
            (loss / c.batch).backward()
            measure.finish_sample(loss,calls,before,after,model.dynamics.training_field_calls)
            sums[2] += model.dynamics.training_field_calls - after
            sums[0] += loss.detach()
            sums[1] += calls
        model.dynamics.count_training_field_calls = False
        if world > 1:
            reduce_grads(model)
            dist.all_reduce(sums)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        measure.before_update(model,opt,grad)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        measure.finish(model,opt)
        if not rank:
            rec = dict(
                step=step,
                stage=stage,
                seconds=time.perf_counter() - tic,
                loss=float(sums[0]) / c.batch,
                forward_calls=int(sums[1]),
                backward_field_reevaluations=int(sums[2]) if track_field else None,
                rank0_peak_cuda_allocated_bytes=(
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                ),
                grad_norm=float(grad),
                lr={g["kind"]: g["lr"] for g in opt.param_groups},
                active_parameters=sum(p.numel() for p in model.parameters() if p.grad is not None),
                items=[[r["dataset"], r["id"]] for r in examples],
            )
            validate = stage == 2 and (
                (step - sum(c.stages[:2])) % c.eval_every == 0 or step == total
            )
            if validate:
                panel = predict(model, dev, f"step-{step:06d}")
                score = metrics(panel)
                rec["dev"] = score
                if score["macro_accuracy"] > best:
                    best = score["macro_accuracy"]
                    chosen = step
            if validate or step == end or (save_every and step % save_every == 0):
                meta = {k: info[k] for k in ("inputs", "sources", "train", "dev", "world_size")}
                save_checkpoint(
                    out / f"step-{step:06d}",
                    model,
                    opt,
                    dict(meta, step=step, best=best, selected=chosen),
                )
                if step == chosen:
                    write(out / "best.json", dict(step=chosen, macro_accuracy=best))
            with (out / "updates.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(rec, allow_nan=False) + "\n")
            print(f"step={step} stage={stage} loss={rec['loss']:.5f} best={chosen}", flush=True)
        if world > 1:
            dist.barrier()
    return dict(last_step=end, selected=chosen, best_dev=best if chosen else None)
