"""Portable run records and tensor-only checkpoints. No object deserialization."""

import hashlib
import json
import os
import platform
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .data import digest, fingerprints


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sources():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def manifest(c, device, paths):
    versions = {}
    for package in [
        "numpy",
        "torch",
        "Pillow",
        "transformers",
        "peft",
        "accelerate",
        "safetensors",
    ]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return dict(
        config=asdict(c),
        python=platform.python_version(),
        packages=versions,
        device=str(device),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        sources=sources(),
        inputs={k: digest(p) for k, p in paths.items()},
    )


def parameters(model):
    return {k: v for k, v in model.named_parameters() if v.requires_grad or "lora_" in k}


def tensors(d):
    return {name: t.detach().contiguous().cpu().clone() for name, t in d.items()}


def save_checkpoint(path, model, optim, state):
    path = Path(path)
    temp = path.with_name("." + path.name + ".partial")
    temp.mkdir()
    pars = parameters(model)
    save_file(tensors(pars), str(temp / "model.safetensors"))
    moments = {
        f"{name}/{key}": t for name, p in pars.items() for key, t in optim.state.get(p, {}).items()
    }
    save_file(tensors(moments), str(temp / "adam.safetensors"))
    write(
        temp / "checkpoint.json",
        dict(
            state,
            weights=digest(temp / "model.safetensors"),
            optimizer=digest(temp / "adam.safetensors"),
            config=asdict(model.cfg),
        ),
    )
    temp.rename(path)


def resolve(path):
    p = Path(path)
    if (p / "best.json").is_file():
        p = p / f"step-{int(read(p / 'best.json')['step']):06d}"
    return p


def restore(model, folder, optim=None):
    path = resolve(folder)
    meta = read(path / "checkpoint.json")
    if digest(path / "model.safetensors") != meta["weights"]:
        raise ValueError("weight digest mismatch")
    params = parameters(model)
    data = load_file(str(path / "model.safetensors"))
    if set(data) != set(params):
        raise ValueError("trainable names differ from checkpoint")
    with torch.no_grad():
        for name, p in params.items():
            if p.shape != data[name].shape:
                raise ValueError(f"shape mismatch: {name}")
            p.copy_(data[name])
    if optim is not None:
        if digest(path / "adam.safetensors") != meta["optimizer"]:
            raise ValueError("optimizer digest mismatch")
        for k, t in load_file(str(path / "adam.safetensors")).items():
            name, slot = k.rsplit("/", 1)
            p = params[name]
            optim.state[p][slot] = t if slot == "step" else t.to(p.device)
    return meta


def stamp(rows):
    # Include associations, so permuting the image files between IDs changes the stamp.
    m = hashlib.sha256()
    for row in rows:
        m.update(json.dumps([row["dataset"], row["id"], row["_hashes"]]).encode() + b"\n")
    return dict(association=m.hexdigest(), identities=fingerprints(rows))
