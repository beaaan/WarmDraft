"""Exact and near-duplicate detection.

Near duplicates: Jaccard similarity >= 0.85 on character 5-gram shingles of the normalised
text (the threshold the VI SMS dataset card uses). MinHash LSH proposes candidate pairs and
every pair is verified with exact Jaccard, so the result has no false positives.
"""

from __future__ import annotations

import numpy as np
from datasketch import MinHash, MinHashLSH

from .text import normalise

THRESHOLD = 0.85
SHINGLE = 5
NUM_PERM = 128


def exact_key(text: str) -> str:
    """Key for exact duplicates: case-folded text with whitespace collapsed."""
    return " ".join(text.casefold().split())


def norm_key(text: str) -> str:
    """Key for template duplicates: normalised text (numbers, links, masks collapsed), whitespace collapsed."""
    return " ".join(normalise(text).split())


def shingles(text: str) -> set[str]:
    t = norm_key(text)
    return {t[i : i + SHINGLE] for i in range(max(1, len(t) - SHINGLE + 1))}


def _minhash(sh: set[str]) -> MinHash:
    m = MinHash(num_perm=NUM_PERM, seed=1)
    m.update_batch([s.encode("utf-8") for s in sh])
    return m


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def near_dup_groups(texts: list[str], threshold: float = THRESHOLD) -> np.ndarray:
    """Group id per text; texts linked by any chain of near-duplicate pairs share a group."""
    sh = [shingles(t) for t in texts]
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    parent = list(range(len(texts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, s in enumerate(sh):
        m = _minhash(s)
        for j in lsh.query(m):
            if jaccard(s, sh[j]) >= threshold:
                parent[find(i)] = find(j)
        lsh.insert(i, m)
    roots = np.array([find(i) for i in range(len(texts))])
    _, groups = np.unique(roots, return_inverse=True)
    return groups


def cross_near_dups(train: list[str], test: list[str], threshold: float = THRESHOLD) -> np.ndarray:
    """Boolean mask over `test`: True where some train text is a near duplicate."""
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    tr_sh = [shingles(t) for t in train]
    for i, s in enumerate(tr_sh):
        lsh.insert(i, _minhash(s))
    hit = np.zeros(len(test), dtype=bool)
    for k, t in enumerate(test):
        s = shingles(t)
        hit[k] = any(jaccard(s, tr_sh[j]) >= threshold for j in lsh.query(_minhash(s)))
    return hit
