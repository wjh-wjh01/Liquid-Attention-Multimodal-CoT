"""Equations 8–29. Single-example memory avoids padding and cross-image edges."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config
from .solver import Field, Work, solve


def grid_edges(blocks, device):
    """Return directed (receiver, sender, weight) for -L. Isolates are absent."""
    pairs = []
    for offset, rows, cols in blocks:
        for r in range(rows):
            for c in range(cols):
                i = offset + r * cols + c
                if c + 1 < cols:
                    pairs.extend([(i, i + 1), (i + 1, i)])
                if r + 1 < rows:
                    pairs.extend([(i, i + cols), (i + cols, i)])
    if not pairs:
        return None
    dst, src = torch.tensor(pairs, device=device).T
    degree = torch.bincount(dst).float()
    return dst, src, (degree[dst] * degree[src]).rsqrt(), degree[dst].reciprocal()


def diffuse(s, edges):
    if edges is None:
        return torch.zeros_like(s)
    dst, src, w, inv_degree = edges
    # Subtract each non-isolated coordinate exactly once via row degree.
    return torch.zeros_like(s).index_add(-1, dst, s[..., src] * w - s[..., dst] * inv_degree)


def positions(n, d, device):
    k = torch.arange(0, d, 2, device=device)
    phase = torch.arange(n, device=device)[:, None] * torch.exp(-math.log(10000) * k / d)
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :d]


@dataclass
class Reasoning:
    thoughts: Tensor
    scores: Tensor
    attention: Tensor
    context: Tensor
    work: Work
    trajectory: list | None
    extra_scores: int = 0
    layout: list | None = None


class Dynamics(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.cfg = c
        self.count_training_field_calls = False
        self.training_field_calls = 0
        d = c.width
        self.slots = nn.Parameter(torch.randn(c.slots, d) / math.sqrt(d))
        self.init = nn.Linear(d, d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.time = nn.Linear(2, d, bias=False)
        self.gate = nn.Linear(3 * d, d)
        self.proposal = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d), nn.Tanh())
        self.thought_tau = nn.Linear(3 * d, d)
        self.score_tau = nn.Linear(d, c.heads)

    def forward(self, memory, nslots, blocks=(), support=None, bias=None, trace=False):
        c = self.cfg
        n, d = memory.shape
        if n < 1 or nslots < 1 or nslots > max([c.slots, *c.slot_map.values()]):
            raise ValueError("empty memory or invalid slot count")
        if support is not None and (
            support.shape != (nslots, n) or support.dtype != torch.bool or not support.any(-1).all()
        ):
            raise ValueError("each slot must allow at least one item")
        if bias is not None and (bias.shape != (nslots, n) or not torch.isfinite(bias).all()):
            raise ValueError("use support for exclusions, bias must be finite")

        def heads(x):
            return x.view(len(x), c.heads, -1).transpose(0, 1)

        key = heads(self.k(memory))
        value = heads(self.v(memory))
        pool = memory.mean(0)
        # Evaluation-only sources can request more slots than the training sources.
        # Interpolation avoids introducing never-trained rows on those datasets.
        slots = self.slots
        if nslots != len(slots):
            slots = F.interpolate(slots.T[None], size=nslots, mode="linear", align_corners=False)[
                0
            ].T
        h0 = slots + self.init(pool)
        edges = grid_edges(blocks, memory.device)

        def drive(h, t):
            phase = self.time(h.new_tensor([math.sin(t), math.cos(t)]))
            return heads(self.q(h) + phase) @ key.transpose(-1, -2) / math.sqrt(d // c.heads)

        def read(s):
            z = s if bias is None else s + bias
            if support is not None:
                z = z.masked_fill(~support, -torch.inf)
            a = z.softmax(-1)
            return a, (a @ value).transpose(0, 1).reshape(nslots, d)

        def gates(h, u):
            x = torch.cat((h, u, pool.expand_as(h)), -1)
            target = h + torch.sigmoid(self.gate(x)) * (self.proposal(x) - h)
            return x, target

        history = c.method not in {"instant", "latent"}
        initial_query = history and c.score_init == "query"
        s0 = drive(h0, 0.0) if initial_query else h0.new_zeros((c.heads, nslots, n))

        self.last_scores = self.last_temperatures = self.last_nfe = 0
        def field(t, state):
            self.last_nfe += 1
            if self.count_training_field_calls:
                self.training_field_calls += 1
            h, s = state
            raw = drive(h, t)
            self.last_scores += 1
            _, u = read(s if history else raw)
            x, th = gates(h, u)
            ah = (c.tau_floor + F.softplus(self.thought_tau(x))).reciprocal()
            if history:
                self.last_temperatures += 1
                rate = (c.tau_floor + F.softplus(self.score_tau(h))).reciprocal().T.unsqueeze(-1)
                ts = raw + c.diffusion * diffuse(s, edges) if c.diffusion else raw
                if support is not None:
                    ts = ts.masked_fill(~support, 0.0)
            else:
                ts = s
                rate = h.new_zeros(())
            return Field((th, ts), (ah, rate))

        if support is not None:
            s0 = s0.masked_fill(~support, 0.0)
        path = [] if trace else None
        if c.method == "latent":
            # Independent recurrent attention control. No persistent scores or ODE.
            h = h0
            if trace:
                path.append((0.0, (h, drive(h, 0.0))))
            for i in range(c.steps):
                raw = drive(h, i / c.steps)
                _, h = gates(h, read(raw)[1])
                if trace:
                    path.append(((i + 1) / c.steps, (h, drive(h, (i + 1) / c.steps))))
            s = drive(h, 1.0)
            work = Work(c.steps, c.steps)
        else:
            (h, s), work = solve(
                field,
                (h0, s0),
                "rk4" if c.method == "instant" else c.method,
                c.steps,
                rtol=c.rtol,
                atol=c.atol,
                cap=c.cap,
                record=path,
                recompute=c.recompute,
                carry_scores=c.carry_scores,
            )
            if not history:
                s = drive(h, 1.0)
                if trace:
                    path = [(t, (hh, drive(hh, t))) for t, (hh, _) in path]
        a, u = read(s)
        return Reasoning(
            h,
            s,
            a,
            u,
            work,
            path,
            int(initial_query or not history) + (len(path) if trace and not history else 0),
        )
