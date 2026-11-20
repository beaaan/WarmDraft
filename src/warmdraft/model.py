"""The bag-of-words MLP and its training loop.

Architecture: binary BoW (V) -> Linear -> ReLU -> H hidden units -> Linear -> C logits, with
H = max(16, C) (docs/PREREG.md, extension). Every first-layer weight belongs to one vocabulary
term and one named hidden unit, which is what lets an LLM write it. All starting points share
this model and this training loop.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

HIDDEN = 16


def hidden_for(n_classes: int) -> int:
    """Hidden width: 16, or one unit per class when there are more than 16 classes."""
    return max(HIDDEN, n_classes)


class BowMLP(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden_for(n_classes) if hidden is None else hidden
        self.hidden = nn.Linear(vocab_size, hidden)  # weight: (hidden, vocab)
        self.out = nn.Linear(hidden, n_classes)  # weight: (classes, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)))


def random_init(vocab_size: int, n_classes: int, seed: int) -> BowMLP:
    """PyTorch's default Linear initialisation (Kaiming-uniform), seeded for paired comparisons."""
    torch.manual_seed(seed)
    return BowMLP(vocab_size, n_classes)


def checkpoint_steps(total: int) -> list[int]:
    """Steps at which a traced run is evaluated (PREREG extension): a fixed early grid, every 300, the last."""
    early = [0, 5, 10, 20, 30, 50, 100, 200, 300]
    return sorted({s for s in early + list(range(600, total, 300)) + [total] if s <= total})


@dataclass
class Trace:
    """Training-dynamics log: the loss at every step and `score(model)` at checkpoint steps.

    `score` only describes the run; it never stops training or selects a model.
    """

    score: Callable[[nn.Module], float]
    losses: list[float] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)

    def check(self, model: nn.Module, step: int) -> None:
        self.steps.append(step)
        self.scores.append(self.score(model))
        model.train()


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 3e-3
    weight_decay: float = 0.0
    min_steps: int = 300
    epochs: int = 5
    batch_size: int = 256
    class_weight: bool = False  # weight class c by n / (C * count_c) in the loss (PREREG part 3, T4)

    def steps(self, n: int) -> int:
        return max(self.min_steps, self.epochs * math.ceil(n / self.batch_size))

    def as_dict(self) -> dict:
        return asdict(self)


def _dense(X: sp.csr_matrix) -> torch.Tensor:
    return torch.from_numpy(X.toarray())


def train(model: BowMLP, X: sp.csr_matrix, y: np.ndarray, cfg: TrainConfig, seed: int, freeze_hidden: bool = False,
          trace: Trace | None = None, fixed_mask: torch.Tensor | None = None) -> BowMLP:
    """Cross-entropy + Adam (L2 via weight_decay). Full batch when n <= batch_size, else shuffled minibatches.

    With `trace`, records the loss of every step and scores the model at `checkpoint_steps`.
    `fixed_mask` (bool, shape of the first-layer weight) marks entries reset to their starting
    values after every optimiser step, so they never move (PREREG part 3, T7).
    """
    n = X.shape[0]
    if n == 0:
        return model
    params = model.out.parameters() if freeze_hidden else model.parameters()
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    weight = None
    if cfg.class_weight:
        counts = np.bincount(np.asarray(y), minlength=model.out.out_features).astype(np.float32)
        weight = torch.from_numpy(np.divide(n, len(counts) * counts, out=np.zeros_like(counts), where=counts > 0))
    held = model.hidden.weight.detach().clone() if fixed_mask is not None else None
    rng = np.random.default_rng(seed)
    full = _dense(X) if n <= cfg.batch_size else None
    order, pos = rng.permutation(n), 0
    total = cfg.steps(n)
    checks = set(checkpoint_steps(total)) if trace is not None else set()
    model.train()
    if 0 in checks:
        trace.check(model, 0)
    for step in range(1, total + 1):
        if full is not None:
            xb, yb = full, yt
        else:
            if pos + cfg.batch_size > n:
                order, pos = rng.permutation(n), 0
            idx = order[pos : pos + cfg.batch_size]
            pos += cfg.batch_size
            xb, yb = _dense(X[idx]), yt[idx]
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(xb), yb, weight=weight)
        loss.backward()
        opt.step()
        if held is not None:
            with torch.no_grad():
                model.hidden.weight.copy_(torch.where(fixed_mask, held, model.hidden.weight))
        if trace is not None:
            trace.losses.append(float(loss.detach()))
            if step in checks:
                trace.check(model, step)
    return model


@torch.no_grad()
def predict_proba(model: BowMLP, X: sp.csr_matrix, batch: int = 4096) -> np.ndarray:
    model.eval()
    parts = [torch.softmax(model(_dense(X[i : i + batch])), dim=1).numpy() for i in range(0, X.shape[0], batch)]
    return np.concatenate(parts)
