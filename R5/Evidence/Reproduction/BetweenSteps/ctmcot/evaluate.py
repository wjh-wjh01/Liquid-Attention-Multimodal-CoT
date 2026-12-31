"""One record per input. Hidden arrays are opt-in and never stored in source control."""

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import load, save_jsonl
from .model import CTMCoT
from .records import manifest, read, resolve, restore, stamp, write


def normalized(x):
    return " ".join(str(x).casefold().split())


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def metrics(rows):
    by = defaultdict(list)
    for r in rows:
        if r["correct"] is not None:
            by[r["dataset"]].append(int(r["correct"]))
    acc = {k: float(np.mean(v)) for k, v in sorted(by.items())}
    result = dict(
        n=len(rows),
        labeled=sum(map(len, by.values())),
        accuracy=acc,
        macro_accuracy=float(np.mean(list(acc.values()))) if acc else None,
        mean_nfe=float(np.mean([r["nfe"] for r in rows])),
        p50_ms=float(np.median([r["latency_ms"] for r in rows])),
        p95_ms=float(np.percentile([r["latency_ms"] for r in rows], 95)),
        fallback_count=sum(r["restart_nfe"] > 0 for r in rows),
    )
    return result


@torch.no_grad()
def predict(model, rows, checkpoint, output=None, states="none"):
    model.eval()
    device = next(model.parameters()).device
    results = []
    if states != "none":
        (output / "states").mkdir()
    for row in rows:
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        guess, scores, z = model.answer(row, trace=states == "path")
        sync(device)
        elapsed = (time.perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        # Endpoint diagnostics are outside the measured prediction interval.
        endpoint_s = None
        if model.cfg.method != "latent":
            dyn = model.dynamics
            # The score time constant needs H only. Its mean is a final-time diagnostic.
            if model.cfg.method != "instant":
                endpoint_s = float(
                    (
                        model.cfg.tau_floor
                        + torch.nn.functional.softplus(dyn.score_tau(z.thoughts))
                    ).mean()
                )
        key = hashlib.sha256(json.dumps([row["dataset"], row["id"]]).encode()).hexdigest()
        state = None
        if states != "none":
            state = "states/" + key + ".npz"
            path = z.trajectory or [(1.0, (z.thoughts, z.scores))]
            np.savez_compressed(
                output / state,
                times=np.array([t for t, _ in path]),
                H=torch.stack([x[0] for _, x in path]).cpu().numpy(),
                S=torch.stack([x[1] for _, x in path]).cpu().numpy(),
                attention=z.attention.cpu().numpy(),
                visual_grids=np.array(z.layout, dtype=np.int64).reshape(-1, 3),
            )
        answer = row.get("answer")
        hit = (
            None
            if answer is None
            else (guess == answer if row["choices"] else normalized(guess) == normalized(answer))
        )
        results.append(
            dict(
                id=row["id"],
                group=row["group"],
                dataset=row["dataset"],
                checkpoint=checkpoint,
                seed=model.cfg.seed,
                method=model.cfg.method,
                steps=model.cfg.steps,
                prediction=guess,
                answer=answer,
                correct=hit,
                choice_log_likelihoods=scores,
                latency_ms=elapsed,
                memory_bytes=peak,
                final_mean_score_tau=endpoint_s,
                visual_grids=z.layout,
                memory_size=z.scores.shape[-1],
                **asdict(z.work),
                extra_score_calls=z.extra_scores,
                state=state,
            )
        )
    return results


def evaluate(
    folder,
    data,
    out,
    device,
    *,
    method=None,
    steps=None,
    states="none",
    allow=False,
    unlabeled=False,
    dev=False,
    cap=None,
    rtol=None,
):
    ck = resolve(folder)
    saved = read(ck / "checkpoint.json")
    cfg = Config(**saved["config"])
    if method and method != cfg.method:
        if method != "adaptive" or cfg.method != "rk4":
            raise ValueError(
                "only an RK4 checkpoint can switch to adaptive inference. Retrain other arms"
            )
        cfg.method = method
    if steps is not None:
        cfg.steps = steps
    if cap is not None:
        cfg.cap = cap
    if rtol is not None:
        cfg.rtol = rtol
        cfg.atol = rtol / 10
    cfg.__post_init__()
    rows = load(data, labels=not unlabeled)
    ids = stamp(rows)
    if set(ids["identities"]) & set(saved["train"]["identities"]):
        raise ValueError("training overlap detected")
    if not dev and set(ids["identities"]) & set(saved["dev"]["identities"]):
        raise ValueError("development overlap. Pass --dev only for tuning")
    if unlabeled and any("answer" in r for r in rows):
        raise ValueError("remove labels from the blind input")
    model = CTMCoT(cfg, device, allow)
    restore(model, ck)
    model.stage(2)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    info = manifest(cfg, device, {"data": data})
    info.update(
        split="dev" if dev else "report",
        checkpoint=saved["weights"],
        source_config=saved["config"],
        training_inputs=saved["inputs"],
        training_sources=saved["sources"],
        stimulus_hash=ids["association"],
        trace=states,
        scoring="choice index or casefolded whitespace-normalized exact match",
    )
    write(out / "manifest.json", info)
    results = predict(model, rows, saved["weights"], out, states)
    save_jsonl(out / "predictions.jsonl", results)
    save_jsonl(out / "errors.jsonl", [r for r in results if r["correct"] is False])
    report = metrics(results)
    write(out / "metrics.json", report)
    return report
