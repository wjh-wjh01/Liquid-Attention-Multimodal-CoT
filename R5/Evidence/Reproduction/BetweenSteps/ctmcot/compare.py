"""Paired macro accuracy with shared-stimulus resampling, fixed datasets and seeds."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .records import read


def panel(paths):
    p = {}
    inputs = {}
    methods = set()
    for root in paths:
        root = Path(root)
        d = read(root / "manifest.json")
        if d["split"] != "report":
            raise ValueError("only final report panels are accepted")
        seed = d["config"]["seed"]
        if seed in inputs:
            raise ValueError("one complete report directory per seed")
        inputs[seed] = (
            d["inputs"]["data"],
            d["stimulus_hash"],
            d["scoring"],
            d["training_inputs"],
            d["training_sources"],
            d["sources"],
        )
        methods.add((d["config"]["method"], d["config"]["steps"]))
        data = (root / "predictions.jsonl").read_text(encoding="utf8").splitlines()
        if not data or len(data) != read(root / "metrics.json")["n"]:
            raise ValueError("incomplete evaluation")
        for line in data:
            r = json.loads(line)
            key = (r["dataset"], r["id"], r["seed"])
            if (
                key in p
                or r["seed"] != seed
                or not isinstance(r["correct"], bool)
                or r["checkpoint"] != d["checkpoint"]
                or (r["method"], r["steps"]) != (d["config"]["method"], d["config"]["steps"])
            ):
                raise ValueError("duplicate, mismatched or unlabeled record")
            p[key] = r
    if len(methods) != 1:
        raise ValueError("mixed methods or steps within one panel")
    return p, inputs, next(iter(methods))


def compare(left, right, reps=10000, seed=728):
    a, ia, ma = panel(left)
    b, ib, mb = panel(right)
    if reps < 100 or not a or a.keys() != b.keys() or ia != ib:
        raise ValueError("paired inputs differ or too few draws")
    by = defaultdict(list)
    groups = {}
    for (task, item, s), row in a.items():
        other = b[task, item, s]
        if any(row[k] != other[k] for k in ("answer", "group")):
            raise ValueError("target/group mismatch")
        if (task, item) in groups and groups[task, item] != row["group"]:
            raise ValueError("unstable group")
        groups[task, item] = row["group"]
        by[task, item].append(100.0 * (int(row["correct"]) - int(other["correct"])))
    if any(len(v) != len(ia) for v in by.values()):
        raise ValueError("incomplete seeds")
    # Draw shared groups within source-membership strata, with fixed methods and seeds.
    members = defaultdict(set)
    for (task, item), g in groups.items():
        members[g].add(task)
    strata = defaultdict(list)
    for g, tasks in members.items():
        strata[tuple(sorted(tasks))].append(g)
    tasks = sorted({k[0] for k in by})
    counts = defaultdict(lambda: np.zeros((2, len(tasks))))
    for (task, item), v in by.items():
        counts[groups[task, item]][:, tasks.index(task)] += [np.mean(v), 1.0]
    base = sum(counts.values())
    point = base[0] / base[1]
    boot = np.zeros((reps, 2, len(tasks)))
    rng = np.random.default_rng(seed)
    for names in sorted(strata):
        m = np.stack([counts[g] for g in sorted(strata[names])])
        size = max(1, 50000 // len(m))
        for i in range(0, reps, size):
            idx = rng.integers(len(m), size=(min(size, reps - i), len(m)))
            boot[i : i + size] += m[idx].sum(1)
    dist = (boot[:, 0] / boot[:, 1]).mean(1)
    return dict(
        left=ma,
        right=mb,
        seeds=sorted(ia),
        items=len(by),
        groups=len(counts),
        left_minus_right_pp=float(point.mean()),
        by_dataset_pp=dict(zip(tasks, point.tolist())),
        percentile95_fixed_seeds_pp=np.percentile(dist, [2.5, 97.5]).tolist(),
        draws=reps,
        resampling_seed=seed,
        scope="accuracy contrast only, no claim of equal compute",
    )
