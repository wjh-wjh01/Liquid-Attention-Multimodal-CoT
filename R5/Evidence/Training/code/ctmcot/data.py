"""Strict local JSONL. Data never execute code and image paths stay below the manifest."""

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_jsonl(path, rows):
    with Path(path).open("x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def load(path, *, labels=True):
    path = Path(path).resolve()
    seen = set()
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        tag = f"{path.name}:{n}"
        if not isinstance(row, dict):
            raise ValueError(tag + " expected object")
        for k in ("id", "dataset", "question", "group"):
            if not isinstance(row.get(k), str) or not row[k].strip():
                raise ValueError(tag + " missing " + k)
        key = row["dataset"], row["id"]
        if key in seen:
            raise ValueError(tag + " duplicate item")
        seen.add(key)
        for k in ("choices", "images", "facts"):
            x = row.setdefault(k, [])
            if not isinstance(x, list) or any(not isinstance(z, str) or not z.strip() for z in x):
                raise ValueError(tag + " expected list of strings for " + k)
        if len(row["choices"]) == 1 or len(set(row["choices"])) != len(row["choices"]):
            raise ValueError(tag + " empty or duplicate alternative")
        if any(not isinstance(row.get(k, ""), str) for k in ("context", "rationale")):
            raise ValueError(tag + " expected string")
        if labels or "answer" in row:
            a = row.get("answer")
            ok = (
                (type(a) is int and 0 <= a < len(row["choices"]))
                if row["choices"]
                else (isinstance(a, str) and bool(a.strip()))
            )
            if not ok:
                raise ValueError(tag + " answer must be zero-based index or open text")
        paths = []
        for name in row["images"]:
            p = (path.parent / name).resolve()
            if Path(name).is_absolute() or not p.is_relative_to(path.parent) or not p.is_file():
                raise ValueError(tag + " missing or external image " + name)
            paths.append(p)
        row["_paths"] = paths
        row["_hashes"] = [digest(p) for p in paths]
        rows.append(row)
    if not rows:
        raise ValueError("empty manifest")
    return rows


def identities(rows):
    items = {("id", r["dataset"], r["id"]) for r in rows}
    groups = {("group", r["group"]) for r in rows}
    images = {("image", s) for r in rows for s in r["_hashes"]}
    return items | groups | images


def fingerprints(rows):
    return sorted(
        hashlib.sha256(json.dumps(x, ensure_ascii=False).encode()).hexdigest()
        for x in identities(rows)
    )


def disjoint(train, dev):
    overlap = identities(train) & identities(dev)
    if overlap:
        raise ValueError(f"split overlap in {len(overlap)} item IDs, groups or image hashes")


def prompt(row, context=True):
    parts = ["Question: " + row["question"]]
    if row["choices"]:
        parts += ["Choices:"] + [f"{i + 1}. {s}" for i, s in enumerate(row["choices"])]
    if context and row.get("context"):
        parts.append("Context: " + row["context"])
    return "\n".join(parts) + "\nAnswer:"


def suffix(row, stage):
    parts = [
        s.strip()
        for s in re.split(r"(?<=[.?!。！？])\s*|\n+", row.get("rationale", ""))
        if s.strip()
    ]
    return " ".join(parts[len(parts) * stage // 2 :])


def draw(rows, seed, update, batch):
    """A balanced, stateless schedule shared by methods and ranks."""
    by = defaultdict(list)
    for r in rows:
        by[r["dataset"]].append(r)
    rng = random.Random(f"ctmcot:{seed}:{update}")
    pools = [sorted(by[k], key=lambda x: x["id"]) for k in sorted(by)]
    return [rng.choice(pools[(i + update) % len(pools)]) for i in range(batch)]


def demo(path):
    """Small generated color task. Only for testing the software."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=False)
    for split, n, start in [("train", 16, 0), ("dev", 4, 16), ("test", 6, 20)]:
        rows = []
        for i in range(start, start + n):
            name = f"tile{i:02}.png"
            image = Image.new("RGB", (32, 32), "white")
            xy = (1 + i % 8, 1 + i // 8, 23 + i % 8, 24 + i // 8)
            ImageDraw.Draw(image).rectangle(xy, fill=["#ef3030", "#2649ed"][i % 2])
            image.save(out / name)
            rows.append(
                dict(
                    dataset="Tiles",
                    id=str(i),
                    group=name,
                    images=[name],
                    question="What color is the rectangle?",
                    choices=["red", "blue"],
                    answer=i % 2,
                    rationale="Find the rectangle. Inspect its color.",
                )
            )
        save_jsonl(out / (split + ".jsonl"), rows)
