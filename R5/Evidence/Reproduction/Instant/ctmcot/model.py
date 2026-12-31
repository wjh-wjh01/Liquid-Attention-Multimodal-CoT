"""Multimodal memory, persistent reasoning, prefix-conditioned answer decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbones import Tiny, Transformers
from .data import prompt, suffix
from .dynamics import Dynamics, positions


class CTMCoT(nn.Module):
    def __init__(self, c, device="cpu", allow_download=False):
        super().__init__()
        self.cfg = c
        self.backbone = (
            Tiny(c.width)
            if c.backend == "tiny"
            else Transformers(c, torch.device(device), allow_download)
        )
        d = c.width
        self.text = nn.Linear(self.backbone.width, d)
        self.visual = nn.Linear(self.backbone.visual_width, d)
        self.norm = nn.LayerNorm(d)
        self.modality = nn.Embedding(3, d)
        self.dynamics = Dynamics(c)
        self.readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.backbone.width))
        self.to(device)

    def stage(self, s):
        if self.cfg.backend == "hf":
            self.backbone.activate(s == 2)

    def memory(self, row):
        c = self.cfg
        b = self.backbone
        ids = b.encode(prompt(row))
        if len(ids) > c.max_prompt:
            ids = b.encode(prompt(row, False))
        if len(ids) > c.max_prompt:
            raise ValueError("question and choices exceed max_prompt")
        tokens = b.tokens(ids)

        def block(x, kind):
            return self.norm(x + positions(len(x), c.width, x.device)) + self.modality.weight[kind]

        chunks = [block(self.text(tokens.float()), 0)]
        blocks = []
        offset = len(ids)
        for p in b.patches(row.get("_paths", [])):
            side = math.isqrt(len(p))
            if side * side != len(p):
                raise ValueError("expected square patch grid")
            blocks.append((offset, side, side))
            chunks.append(block(self.visual(p.float()), 1))
            offset += len(p)
        for fact in row.get("facts", []):
            v = b.tokens(b.encode(fact))
            chunks.append(block(self.text(v.float()), 2))
        return torch.cat(chunks), blocks, tokens

    def reason(self, row, trace=False):
        memory, blocks, tokens = self.memory(row)
        z = self.dynamics(memory, self.cfg.slots_for(row["dataset"]), blocks, trace=trace)
        z.layout = blocks
        # Slots first expose each hypothesis, then two pooled vectors (Eq. 29).
        states = torch.cat(
            [z.thoughts, z.thoughts.mean(0, keepdim=True), z.context.mean(0, keepdim=True)]
        )
        prefix = torch.cat([tokens.float(), self.readout(states)])
        if not torch.isfinite(prefix).all():
            raise FloatingPointError("nonfinite prefix")
        return z, prefix

    def nll(self, prefix, s, *, rationale=False):
        b = self.backbone
        ids = b.encode(s)
        if rationale:
            ids = ids[: self.cfg.max_rationale - 1]
        elif len(ids) + 1 > self.cfg.max_answer:
            raise ValueError("candidate exceeds max_answer")
        ids = ids + [b.stop]
        logits = b.logits(prefix, ids[:-1], len(ids))
        return F.cross_entropy(
            logits,
            torch.tensor(ids, device=prefix.device),
            reduction="sum" if rationale else "mean",
        )

    def choices(self, row, prefix):
        return torch.stack([-self.nll(prefix, s) for s in row["choices"]])

    def forward(self, row, stage):
        z, prefix = self.reason(row)
        if row["choices"]:
            scores = self.choices(row, prefix)
            loss = -scores.log_softmax(0)[row["answer"]]
        else:
            loss = self.nll(prefix, row["answer"])
        remaining = suffix(row, stage)
        if remaining and self.cfg.rationale_weight:
            loss = loss + self.cfg.rationale_weight * self.nll(prefix, remaining, rationale=True)
        return loss, z.work.nfe

    @torch.no_grad()
    def answer(self, row, trace=False):
        z, prefix = self.reason(row, trace)
        if row["choices"]:
            scores = self.choices(row, prefix)
            if not torch.isfinite(scores).all():
                raise FloatingPointError("nonfinite answer scores")
            return int(scores.argmax()), scores.tolist(), z
        ids = []
        for _ in range(self.cfg.max_answer):
            logits = self.backbone.logits(prefix, ids, 1)[0]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite token logits")
            nxt = int(logits.argmax())
            if nxt == self.backbone.stop:
                break
            ids.append(nxt)
        return self.backbone.decode(ids), None, z
