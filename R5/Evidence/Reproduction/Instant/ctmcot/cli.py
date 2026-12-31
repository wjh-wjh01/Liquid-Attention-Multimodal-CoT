"""Command-line entry point. All output directories must be fresh."""

import json
import os
from argparse import ArgumentParser
from pathlib import Path

from .config import Config
from .data import demo, disjoint, load


def parser():
    root = ArgumentParser(prog="ctmcot")
    sub = root.add_subparsers(dest="action", required=True)
    sub.add_parser("demo", help="generate local image QA fixtures").add_argument("output")
    a = sub.add_parser("check", help="validate labeled, mutually disjoint manifests")
    a.add_argument("paths", nargs="+")

    def common(p):
        p.add_argument("--device", default="cpu")
        p.add_argument("--allow-download", action="store_true")
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--steps", type=int)

    a = sub.add_parser("train", help="new run or exact continuation into a fresh directory")
    common(a)
    a.add_argument("--config", required=True)
    a.add_argument("--train", required=True)
    a.add_argument("--dev", required=True)
    a.add_argument("--seed", type=int)
    a.add_argument("--method", choices=["rk4", "discrete", "instant", "latent"])
    a.add_argument("--save-every", type=int, default=0)
    a.add_argument("--resume", help="specific step directory with model and Adam tensors")
    a.add_argument("--stop-after", type=int)
    a = sub.add_parser("eval", help="evaluate a selected checkpoint and save predictions")
    common(a)
    a.add_argument("--run", required=True)
    a.add_argument("--data", required=True)
    a.add_argument("--states", choices=["none", "final", "path"], default="none")
    a.add_argument(
        "--dev", action="store_true", help="allow tuning split, excluded from final analysis"
    )
    a.add_argument("--unlabeled", action="store_true")
    a.add_argument("--adaptive", action="store_true")
    a.add_argument("--cap", type=int)
    a.add_argument("--rtol", type=float)
    a = sub.add_parser("compare", help="paired, grouped bootstrap across complete seeds")
    a.add_argument("--left", nargs="+", required=True)
    a.add_argument("--right", nargs="+", required=True)
    a.add_argument("--draws", type=int, default=10000)
    a.add_argument("--seed", type=int, default=728)
    a.add_argument("--output", type=Path)
    return root


def main(args=None):
    a = parser().parse_args(args)
    if a.action == "demo":
        demo(a.output)
        print("Generated training, development and test fixtures under", a.output)
        return
    if a.action == "check":
        panels = []
        for path in a.paths:
            rows = load(path)
            for other in panels:
                disjoint(rows, other)
            panels.append(rows)
        result = {"valid": True, "counts": list(map(len, panels))}
    elif a.action == "compare":
        from .compare import compare

        result = compare(a.left, a.right, a.draws, a.seed)
        if a.output:
            with a.output.open("x", encoding="utf8") as f:
                json.dump(result, f, indent=2)
    else:
        import torch

        device = torch.device(a.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if a.action == "train":
            from .train import train

            c = Config.read(a.config)
            for name in ("method", "steps", "seed"):
                if getattr(a, name) is not None:
                    setattr(c, name, getattr(a, name))
            c.__post_init__()
            result = train(
                c,
                a.train,
                a.dev,
                a.out,
                device,
                allow=a.allow_download,
                resume=a.resume,
                stop_after=a.stop_after,
                save_every=a.save_every,
            )
        else:
            from .evaluate import evaluate

            if (a.rtol is not None or a.cap is not None) and not a.adaptive:
                raise ValueError("--cap and --rtol require --adaptive")
            result = evaluate(
                a.run,
                a.data,
                a.out,
                device,
                method="adaptive" if a.adaptive else None,
                steps=a.steps,
                states=a.states,
                allow=a.allow_download,
                dev=a.dev,
                unlabeled=a.unlabeled,
                cap=a.cap,
                rtol=a.rtol,
            )
    if int(os.getenv("RANK", "0")) == 0:
        print(json.dumps(result, indent=2, ensure_ascii=False))
