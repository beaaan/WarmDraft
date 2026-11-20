"""The bag-of-words MLP and its training loop.

Architecture: binary BoW (V) -> Linear -> ReLU -> 16 hidden units -> Linear -> C logits.
Every first-layer weight belongs to one vocabulary term and one named hidden unit, which is
what lets an LLM write it. All starting points share this model and this training loop.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

HIDDEN = 16


class BowMLP(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, hidden: int = HIDDEN):
        super().__init__()
        self.hidden = nn.Linear(vocab_size, hidden)  # weight: (hidden, vocab)
        self.out = nn.Linear(hidden, n_classes)  # weight: (classes, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)))


def random_init(vocab_size: int, n_classes: int, seed: int) -> BowMLP:
    """PyTorch's default Linear initialisation (Kaiming-uniform), seeded for paired comparisons."""
    torch.manual_seed(seed)
    return BowMLP(vocab_size, n_classes)


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 3e-3
    weight_decay: float = 0.0
    min_steps: int = 300
    epochs: int = 5
    batch_size: int = 256

    def steps(self, n: int) -> int:
        return max(self.min_steps, self.epochs * math.ceil(n / self.batch_size))

    def as_dict(self) -> dict:
        return asdict(self)


def _dense(X: sp.csr_matrix) -> torch.Tensor:
    return torch.from_numpy(X.toarray())


def train(model: BowMLP, X: sp.csr_matrix, y: np.ndarray, cfg: TrainConfig, seed: int, freeze_hidden: bool = False) -> BowMLP:
    """Cross-entropy + Adam (L2 via weight_decay). Full batch when n <= batch_size, else shuffled minibatches."""
    n = X.shape[0]
    if n == 0:
        return model
    params = model.out.parameters() if freeze_hidden else model.parameters()
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    rng = np.random.default_rng(seed)
    full = _dense(X) if n <= cfg.batch_size else None
    order, pos = rng.permutation(n), 0
    model.train()
    for _ in range(cfg.steps(n)):
        if full is not None:
            xb, yb = full, yt
        else:
            if pos + cfg.batch_size > n:
                order, pos = rng.permutation(n), 0
            idx = order[pos : pos + cfg.batch_size]
            pos += cfg.batch_size
            xb, yb = _dense(X[idx]), yt[idx]
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(xb), yb).backward()
        opt.step()
    return model


@torch.no_grad()
def predict_proba(model: BowMLP, X: sp.csr_matrix, batch: int = 4096) -> np.ndarray:
    model.eval()
    parts = [torch.softmax(model(_dense(X[i : i + batch])), dim=1).numpy() for i in range(0, X.shape[0], batch)]
    return np.concatenate(parts)
