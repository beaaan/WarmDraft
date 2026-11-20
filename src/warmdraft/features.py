"""Vocabulary and binary bag-of-words features.

The vocabulary is fitted on the unlabelled train-pool text only (labels are never read),
so it is fixed before any label budget is drawn and before the LLM writes weights.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .text import ngrams

VOCAB_SIZE = 2000
MIN_DF = 2


@dataclass(frozen=True)
class Vocab:
    terms: tuple[str, ...]
    df: tuple[int, ...]  # document frequency in the train pool, same order as terms

    @property
    def index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.terms)}

    def __len__(self) -> int:
        return len(self.terms)


def fit_vocab(texts, size: int = VOCAB_SIZE, min_df: int = MIN_DF) -> Vocab:
    df: Counter[str] = Counter()
    for t in texts:
        df.update(set(ngrams(t)))
    # Highest document frequency first; ties broken alphabetically so the vocabulary is deterministic.
    ranked = sorted(((c, w) for w, c in df.items() if c >= min_df), key=lambda cw: (-cw[0], cw[1]))[:size]
    return Vocab(tuple(w for _, w in ranked), tuple(c for c, _ in ranked))


def featurise(texts, vocab: Vocab) -> sp.csr_matrix:
    """Binary presence matrix, shape (n_texts, len(vocab)), float32 CSR."""
    index = vocab.index
    indptr, indices = [0], []
    for t in texts:
        cols = sorted({index[g] for g in ngrams(t) if g in index})
        indices.extend(cols)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    return sp.csr_matrix((data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)), shape=(len(indptr) - 1, len(vocab)))
