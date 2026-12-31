"""Differentiable fixed-step integrators and a budgeted inference solver.

All methods operate on a pair (thoughts, scores). Exponential updates use the
same frozen drives and rates at the OLD pair for both updates. The adaptive
algorithm deliberately does not reuse stage 7, so each trial costs seven calls.
"""

from dataclasses import dataclass
from typing import Callable, NamedTuple

import torch
from torch import Tensor

State = tuple[Tensor, Tensor]


class Field(NamedTuple):
    targets: State
    rates: State

    def derivative(self, y: State) -> State:
        return tuple((u - x) * a for x, u, a in zip(y, self.targets, self.rates, strict=True))


@dataclass(frozen=True)
class Work:
    nfe: int
    accepted: int
    rejected: int = 0
    restart_nfe: int = 0


def advance(y, ks, coeff, h):
    return tuple(
        x + h * sum(c * k[i] for c, k in zip(coeff, ks, strict=True) if c) for i, x in enumerate(y)
    )


# Dormand & Prince (1980), embedded 5(4). Each row uses only prior stages.
_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_B4 = (5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40)
_C = (0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1)


def solve(
    f: Callable[[float, State], Field],
    initial: State,
    method: str,
    steps: int,
    *,
    rtol=1e-3,
    atol=1e-4,
    cap=32,
    record=None,
    recompute=False,
    carry_scores=True,
):
    """Integrate on [0,1]. Optionally emit accepted states, including t=0.

    On fallback the recorder is reset to the trajectory actually returned.
    A positive restart_nfe distinguishes a full restart from a successful solve.
    """
    if method not in {"rk4", "discrete", "adaptive"} or steps < 1:
        raise ValueError("expected rk4, discrete or adaptive with positive steps")
    if not (rtol > 0 and atol > 0 and cap >= 0):
        raise ValueError("invalid adaptive settings")
    if record is not None:
        record.clear()
        record.append((0.0, initial))
    calls = 0

    def field(t, x):
        nonlocal calls
        calls += 1
        return f(t, x)

    def rhs(t, x):
        return field(t, x).derivative(x)

    y = initial
    if method == "adaptive":
        if torch.is_grad_enabled():
            raise ValueError("adaptive inference requires torch.no_grad()")
        t = 0.0
        h = 0.25
        accepted = rejected = 0
        while t < 1:
            if calls + 7 > cap or h < 1e-8:
                z, w = solve(f, initial, "rk4", steps, record=record)
                return z, Work(calls + w.nfe, accepted, rejected, w.nfe)
            h = min(h, 1 - t)
            ks = []
            for c, row in zip(_C, _A, strict=True):
                trial = advance(y, ks, row, h) if row else y
                ks.append(rhs(t + h * c, trial))
            low = advance(y, ks, _B4, h)
            err = max(
                float(((a - b).abs() / (atol + rtol * torch.maximum(a.abs(), x.abs()))).amax())
                for a, b, x in zip(trial, low, y, strict=True)
            )
            if err <= 1:
                t += h
                y = trial
                accepted += 1
                if record is not None:
                    record.append((t, y))
            else:
                rejected += 1
            h *= min(5.0, max(0.2, 0.9 * max(err, 1e-12) ** (-0.2)))
        return y, Work(calls, accepted, rejected)
    h = 1 / steps

    def step(t, x):
        if method == "discrete":
            u, a = field(t, x)
            return tuple(
                xi + (-torch.expm1(-ai * h)) * (ui - xi) for xi, ui, ai in zip(x, u, a, strict=True)
            )
        k1 = rhs(t, x)
        k2 = rhs(t + h / 2, advance(x, [k1], [0.5], h))
        k3 = rhs(t + h / 2, advance(x, [k2], [0.5], h))
        k4 = rhs(t + h, advance(x, [k3], [1], h))
        return advance(x, [k1, k2, k3, k4], [1 / 6, 1 / 3, 1 / 3, 1 / 6], h)

    for i in range(steps):
        # Only intervention. Reset S at boundaries 1..11, never H or final S.
        if i and not carry_scores:
            y = (y[0], torch.zeros_like(y[1]))
        if recompute and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            y = checkpoint(lambda *xs, t=i * h: step(t, xs), *y, use_reentrant=False)
        else:
            y = step(i * h, y)
        if record is not None:
            record.append(((i + 1) * h, y))
    return y, Work(calls, steps)
