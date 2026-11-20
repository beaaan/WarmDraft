"""Nested, stratified label budgets with paired seeds.

For a seed, `nested_order` returns one ordering of the train pool; budget b is its first b
items. Smaller budgets are therefore subsets of larger ones, and every arm that uses the
same seed sees exactly the same labelled examples.
"""

from __future__ import annotations

import numpy as np

BUDGETS = (0, 8, 16, 32, 64, 128, 256, 512, "all")
SEEDS = tuple(range(10))


def nested_order(labels: np.ndarray, seed: int) -> np.ndarray:
    """Interleave classes in proportion to their frequency, shuffled within class.

    The item of within-class rank r in class c gets key r / p_c, so the first C items hold one
    example per class and every prefix stays close to the pool's class balance.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    keys = np.empty(len(labels))
    for c, n in zip(classes, counts):
        members = rng.permutation(np.flatnonzero(labels == c))
        keys[members] = np.arange(n) / (n / len(labels))
    tiebreak = rng.random(len(labels))
    return np.lexsort((tiebreak, keys))


def take(order: np.ndarray, budget) -> np.ndarray:
    return order if budget == "all" else order[: int(budget)]
