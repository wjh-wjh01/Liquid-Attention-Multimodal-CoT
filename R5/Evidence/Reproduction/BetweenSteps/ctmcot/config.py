"""Experiment configuration. Refuse misspelled keys and implicit 7B downloads."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    backend: str = "tiny"
    width: int = 32
    heads: int = 4
    slots: int = 4
    slot_map: dict[str, int] = field(default_factory=dict)
    tau_floor: float = 0.05
    diffusion: float = 0.1
    score_init: str = "zero"
    carry_scores: bool = True
    method: str = "rk4"
    steps: int = 2
    cap: int = 32
    rtol: float = 0.001
    atol: float = 0.0001
    recompute: bool = False
    seed: int = 13
    stages: list[int] = field(default_factory=lambda: [2, 2, 4])
    batch: int = 2
    eval_every: int = 2
    warmup: int = 1
    lr: float = 0.003
    lr_lm: float = 2e-5
    lr_vision: float = 1e-5
    rationale_weight: float = 0.1
    max_prompt: int = 512
    max_answer: int = 96
    max_rationale: int = 256
    language: str = ""
    vision: str = ""
    language_revision: str = ""
    vision_revision: str = ""
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05

    def __post_init__(self):
        if self.backend not in {"tiny", "hf"}:
            raise ValueError("unknown backend")
        if self.method not in {"rk4", "discrete", "instant", "adaptive", "latent"}:
            raise ValueError("unknown method")
        if self.score_init not in {"zero", "query"}:
            raise ValueError("bad score_init")
        if (
            min(
                self.width,
                self.heads,
                self.slots,
                self.steps,
                self.batch,
                self.eval_every,
                self.max_prompt,
                self.max_answer,
                self.max_rationale,
                self.rank,
                self.alpha,
                *self.slot_map.values(),
            )
            < 1
            or self.width % self.heads
        ):
            raise ValueError("positive dimensions and steps required, width must divide into heads")
        if len(self.stages) != 3 or min(self.stages) < 0 or self.stages[-1] < 1:
            raise ValueError("stages must have three lengths and a nonempty final stage")
        if (
            min(self.tau_floor, self.lr, self.lr_lm, self.lr_vision, self.rtol, self.atol) <= 0
            or min(self.diffusion, self.rationale_weight, self.cap, self.warmup) < 0
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("invalid rates or loss settings")
        if self.backend == "hf" and (not self.language or not self.vision):
            raise ValueError("supply both language and vision checkpoints")

    @classmethod
    def read(cls, path):
        return cls(**tomllib.loads(Path(path).read_text(encoding="utf8")))

    def stage(self, update):
        return int(update > self.stages[0]) + int(update > sum(self.stages[:2]))

    def slots_for(self, dataset):
        return self.slot_map.get(dataset, self.slots)
