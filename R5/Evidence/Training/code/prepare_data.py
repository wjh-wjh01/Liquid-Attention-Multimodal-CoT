"""Convert local benchmark exports to CT-MCoT JSONL, without fetching assets.

Keep images beneath the directory containing --out. Input can be an array,
a dictionary keyed by question ID, or JSONL. Supply a per-question image map
for external images. Human-curated cluster IDs override the default grouping.
"""

import argparse
import ast
import json
import re
import tempfile
from pathlib import Path

from ctmcot.data import load, save_jsonl


def records(path):
    text = path.read_text(encoding="utf8")
    if path.suffix == ".jsonl":
        yield from ((None, json.loads(line)) for line in text.splitlines() if line.strip())
    else:
        obj = json.loads(text)
        if isinstance(obj, dict):
            yield from obj.items()
        else:
            yield from ((None, x) for x in obj)


def resolve_answer(a, options):
    if not options:
        return str(a).strip()
    if type(a) is int:
        return a
    s = str(a).strip()
    if len(s) == 1 and "A" <= s.upper() <= "Z" and ord(s.upper()) - 65 < len(options):
        index = ord(s.upper()) - 65
        if s in options and index != options.index(s):
            raise ValueError("ambiguous answer, convert to a zero-based index")
        return index
    if s in options:
        return options.index(s)
    raise ValueError("expected a letter, choice text or integer index")


def convert(name, r, key, images, group_map, training=False, blind=False):
    if key is None:
        key = next((r[k] for k in ("question_id", "pid", "id", "index") if k in r), None)
    if key is None:
        raise ValueError("stable question ID required")
    uid = str(key)
    q = r["question"].strip()
    choices = r.get("choices", r.get("options")) or []
    a = r.get("correct_choice_idx", r.get("answer"))
    if isinstance(choices, str):
        if len(choices) > 20000:
            raise ValueError("unexpected choice encoding")
        choices = ast.literal_eval(choices)
    if not isinstance(choices, list):
        raise ValueError("expected option list")
    if name == "MMStar" and not choices:
        matches = list(re.finditer(r"(?:^|\s|\()([A-E])[.):]\s*", q))
        if len(matches) < 2 or any(x.group(1) != chr(65 + i) for i, x in enumerate(matches)):
            raise ValueError(f"export explicit choices for MMStar {uid}")
        choices = [
            q[m.end() : matches[i + 1].start() if i + 1 < len(matches) else None].strip()
            for i, m in enumerate(matches)
        ]
        q = q[: matches[0].start()].strip()
    photos = images.get(uid, r.get("images"))
    if photos is None:
        if name == "ScienceQA":
            photos = [f"{r['split']}/{uid}/{r['image']}"] if r.get("image") else []
        elif name == "MMMU":
            photos = [r[f"image_{i}"] for i in range(1, 8) if r.get(f"image_{i}")]
        elif isinstance(r.get("image"), str):
            photos = [r["image"]]
        else:
            photos = []
    if isinstance(photos, str):
        photos = [photos]
    if not isinstance(photos, list) or not all(isinstance(z, str) for z in photos):
        raise ValueError(f"save images locally and provide image map for {uid}")
    if not photos and (
        name in {"MathVista", "MMStar", "A-OKVQA"} or r.get("image") or "image 1" in q.lower()
    ):
        raise ValueError(f"missing image for {uid}")
    group = group_map.get(
        uid, r.get("group") or (f"coco:{r['image_id']}" if name == "A-OKVQA" else name + ":" + uid)
    )
    row = dict(id=uid, group=str(group), dataset=name, question=q, choices=choices, images=photos)
    if name == "ScienceQA":
        row["context"] = r.get("hint") or ""
    if not blind:
        if a is None or a == "":
            raise ValueError(f"label missing for {uid}, use --blind for held-out labels")
        row["answer"] = resolve_answer(a, choices)
    if training and name == "ScienceQA":
        row["rationale"] = r.get("solution") or ""
    if training and name == "A-OKVQA":
        row["rationale"] = next((x for x in r.get("rationales", []) if x.strip()), "")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["ScienceQA", "A-OKVQA", "MMMU", "MMStar", "MathVista"])
    p.add_argument("source", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--groups", type=Path)
    p.add_argument("--split", help="filter the split field when present in every row")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--training", action="store_true")
    g.add_argument("--blind", action="store_true")
    a = p.parse_args()

    def mapping(path):
        return json.loads(path.read_text(encoding="utf8")) if path else {}

    paths = mapping(a.images)
    groups = mapping(a.groups)
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    rows = (
        convert(a.name, r, k, paths, groups, a.training, a.blind)
        for k, r in records(a.source)
        if not a.split or r["split"] == a.split
    )
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmpdir:
        tmp = Path(tmpdir) / "rows.jsonl"
        save_jsonl(tmp, rows)
        # Validate relative paths against the final parent, guarding against overwrites.
        with a.out.open("xb") as target:
            target.write(tmp.read_bytes())
        try:
            count = len(load(a.out, labels=not a.blind))
        except Exception:
            a.out.unlink()
            raise
    print(f"Validated {count} items in {a.out}")


if __name__ == "__main__":
    main()
