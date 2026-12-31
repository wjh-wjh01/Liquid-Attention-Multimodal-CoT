"""Run or audit the same-module, history-preserving RK4 / discrete comparison."""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from ctmcot.config import Config

HERE = Path(__file__).resolve().parent
PRETRAINED = "Qwen/Qwen2.5-7B-Instruct"
METHODS = ("rk4", "discrete")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def config_invariants(config):
    return {k: v for k, v in config.items() if k not in ("method", "steps")}


def verify_seed(root, seed, cfg):
    arms = []
    for method in METHODS:
        training = root / f"{method}-{seed}"
        report = root / f"report-{method}-{seed}"
        steps = cfg.steps if method == "rk4" else 4 * cfg.steps
        tm = read(training / "manifest.json")
        rm = read(report / "manifest.json")
        journal = jsonl(training / "updates.jsonl")
        best = read(training / "best.json")["step"]
        ck = read(training / f"step-{best:06d}" / "checkpoint.json")
        rows = jsonl(report / "predictions.jsonl")
        if (
            rm["split"] != "report"
            or rm["trace"] != "none"
            or tm["config"] != rm["config"]
            or ck["config"] != tm["config"]
            or rm["checkpoint"] != ck["weights"]
            or tm["config"]["method"] != method
            or tm["config"]["steps"] != steps
            or tm["config"]["seed"] != seed
        ):
            raise ValueError(f"wrong split, method, settings or checkpoint: {report}")
        if [x["step"] for x in journal] != list(range(1, sum(cfg.stages) + 1)):
            raise ValueError(f"incomplete training steps: {training}")
        if not rows or len(rows) != read(report / "metrics.json")["n"]:
            raise ValueError(f"incomplete predictions: {report}")
        if any(x["nfe"] != 4 * cfg.steps or x["restart_nfe"] != 0 for x in rows):
            raise ValueError(f"unexpected paired field-call budget: {report}")
        if any(x["forward_calls"] != len(x["items"]) * 4 * cfg.steps for x in journal):
            raise ValueError(f"unexpected forward calls in training: {training}")
        arms.append((tm, rm, journal, rows))
    a, b = arms
    if config_invariants(a[0]["config"]) != config_invariants(b[0]["config"]):
        raise ValueError("training configurations differ beyond solver and steps")
    for field in (
        "inputs",
        "total_parameters",
        "trainable_names",
        "world_size",
        "sources",
        "device",
        "gpu",
        "packages",
    ):
        if a[0][field] != b[0][field]:
            raise ValueError(f"paired training metadata differ: {field}")
    for field in ("inputs", "scoring", "stimulus_hash", "device", "gpu", "packages"):
        if a[1][field] != b[1][field]:
            raise ValueError(f"paired evaluation metadata differ: {field}")
    for x, y in zip(a[2], b[2], strict=True):
        if any(x[k] != y[k] for k in ("step", "stage", "items", "active_parameters", "lr")):
            raise ValueError("paired training draw or active parameters differ")

    def keys(rows):
        return [(r["dataset"], r["id"], r["group"], r["answer"]) for r in rows]

    if keys(a[3]) != keys(b[3]) or len({k[:2] for k in keys(a[3])}) != len(a[3]):
        raise ValueError("held-out examples or order differ, or duplicate IDs")
    if [r["extra_score_calls"] for r in a[3]] != [r["extra_score_calls"] for r in b[3]]:
        raise ValueError("extra score calls differ")
    records = []
    for method, (tm, rm, journal, rows) in zip(METHODS, arms, strict=True):
        records.append(
            dict(
                seed=seed,
                method=method,
                backend=cfg.backend,
                dataset_scope=(
                    "synthetic engineering smoke test"
                    if cfg.backend == "tiny"
                    else "multiple-choice panel, source provenance must be reviewed"
                ),
                total_parameters=tm["total_parameters"],
                last_step_active_parameters=journal[-1]["active_parameters"],
                update_count=len(journal),
                items_per_update=len(journal[0]["items"]),
                nfe_per_item=rows[0]["nfe"],
                training_forward_NFE=sum(x["forward_calls"] for x in journal),
                training_backward_field_reevaluations=sum(
                    x["backward_field_reevaluations"] for x in journal
                ),
                optimizer_step_seconds_sum=sum(x["seconds"] for x in journal),
                checkpoint_sha256=rm["checkpoint"],
                items=len(rows),
                accuracy=sum(r["correct"] is True for r in rows) / len(rows),
            )
        )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, default=[13, 21, 42])
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    cfg = Config.read(a.config)
    if cfg.method != "rk4" or len(set(a.seeds)) != len(a.seeds):
        p.error("select an RK4 config and unique seeds")
    if cfg.backend == "hf" and (cfg.language != PRETRAINED or not a.device.startswith("cuda")):
        p.error("this 7B workflow requires the pinned Qwen2.5-7B-Instruct and CUDA")
    train, dev, test = [a.data / f"{s}.jsonl" for s in ("train", "dev", "test")]
    module = [sys.executable, "-m", "ctmcot"]
    common = ["--device", a.device] + (["--allow-download"] if a.allow_download else [])
    commands = [module + ["check", train, dev, test]]
    for seed in a.seeds:
        for method in METHODS:
            steps = cfg.steps if method == "rk4" else 4 * cfg.steps
            home = a.out / f"{method}-{seed}"
            commands += [
                module
                + [
                    "train",
                    "--config",
                    a.config,
                    "--train",
                    train,
                    "--dev",
                    dev,
                    "--method",
                    method,
                    "--steps",
                    steps,
                    "--seed",
                    seed,
                    "--out",
                    home,
                    *common,
                ],
                module
                + [
                    "eval",
                    "--run",
                    home,
                    "--data",
                    test,
                    "--out",
                    a.out / f"report-{method}-{seed}",
                    *common,
                ],
            ]
    commands.append(
        module
        + [
            "compare",
            "--left",
            *[a.out / f"report-rk4-{s}" for s in a.seeds],
            "--right",
            *[a.out / f"report-discrete-{s}" for s in a.seeds],
            "--output",
            a.out / "paired_accuracy.json",
        ]
    )
    commands = [list(map(str, c)) for c in commands]
    if a.dry_run:
        print("\n".join(shlex.join(c) for c in commands))
        return
    import torch

    from ctmcot.data import disjoint, load

    if cfg.backend == "hf":
        if not torch.cuda.is_available():
            p.error("no accessible CUDA device; no 7B experiment was started")
        torch.cuda.set_device(torch.device(a.device) if a.device != "cuda" else 0)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            p.error("native BF16 support is required for the pinned 7B config")
        if torch.cuda.mem_get_info()[0] < 16 * 2**30:
            p.error("less than 16 GiB free before loading; even 16 GiB does not assure training")
    panels = [load(path) for path in (train, dev, test)]
    for i, panel in enumerate(panels):
        for other in panels[:i]:
            disjoint(panel, other)
        if any(not row["choices"] for row in panel):
            p.error(
                "run this wrapper on multiple-choice rows only; official open-answer "
                "normalization and scoring must be added separately"
            )
    a.out.mkdir(parents=True)
    (a.out / "commands.json").write_text(json.dumps(commands, indent=2) + "\n", encoding="utf-8")
    for command in commands[:-1]:
        print(shlex.join(command), flush=True)
        subprocess.run(command, check=True, env=os.environ.copy())
    rows = [row for seed in a.seeds for row in verify_seed(a.out, seed, cfg)]
    subprocess.run(commands[-1], check=True)
    with (a.out / "paired_audit.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Verified equal paired forward-field call budgets; not an equal-FLOPs claim.")


if __name__ == "__main__":
    main()
