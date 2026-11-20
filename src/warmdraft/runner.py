"""Shared experiment plumbing: cached features per (dataset, scheme) and one-run functions.

`prepare` featurises a split once and caches it under runs/cache/, so worker processes load
it from disk instead of receiving it through pickling. Each run function draws its labelled
subset with `budgets.nested_order`, so all models with the same seed share the same labels.
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from . import data
from .budgets import nested_order, take
from .features import MIN_DF, Vocab, featurise, fit_vocab
from .metrics import evaluate
from .model import TrainConfig, predict_proba, random_init, train
from .text import ngrams

CACHE = data.ROOT / "runs" / "cache"
# Worker processes for parallel grids. Each one imports CUDA PyTorch (~1-2 GB of committed memory on
# Windows), so the default stays small; override with WARMDRAFT_WORKERS.
MAX_WORKERS = int(os.environ.get("WARMDRAFT_WORKERS", "4"))


@dataclass
class Prepared:
    name: str
    scheme: str
    n_classes: int
    vocab: Vocab
    X_train: sp.csr_matrix  # binary BoW over vocab
    X_test: sp.csr_matrix
    T_train: sp.csr_matrix  # TF-IDF (uni+bigram, min_df 2) for the classic baselines
    T_test: sp.csr_matrix
    y_train: np.ndarray
    y_test: np.ndarray
    ids_train: np.ndarray  # dataset row IDs, aligned with X_train rows
    ids_test: np.ndarray


def prepare(name: str, scheme: str = "official") -> Prepared:
    path = CACHE / f"{name}__{scheme}.v2.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    split = data.load(name, scheme)
    pool = data.vocab_pool(name)
    vocab = fit_vocab(pool)
    tfidf = TfidfVectorizer(analyzer=ngrams, min_df=MIN_DF, sublinear_tf=True, dtype=np.float32).fit(pool)
    tr, te = split.train["text"].tolist(), split.test["text"].tolist()
    prep = Prepared(
        name, scheme, split.n_classes, vocab,
        featurise(tr, vocab), featurise(te, vocab),
        tfidf.transform(tr).tocsr(), tfidf.transform(te).tocsr(),
        split.train["label"].to_numpy(), split.test["label"].to_numpy(),
        split.train["id"].to_numpy(), split.test["id"].to_numpy(),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(prep))
    return prep


def single_thread() -> None:
    """Call in each worker process: parallelism comes from processes, not BLAS threads."""
    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def labelled(prep: Prepared, budget, seed: int) -> np.ndarray:
    return take(nested_order(prep.y_train, seed), budget)


def run_mlp_random(prep: Prepared, budget, seed: int, cfg: TrainConfig) -> dict:
    idx = labelled(prep, budget, seed)
    model = random_init(len(prep.vocab), prep.n_classes, seed)
    train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed)
    return evaluate(prep.y_test, predict_proba(model, prep.X_test))


def _all_classes(prep: Prepared, clf) -> np.ndarray:
    """Test probabilities with one column per class; classes absent from the label sample get 0."""
    proba = np.zeros((prep.X_test.shape[0], prep.n_classes), dtype=np.float64)
    proba[:, clf.classes_] = clf.predict_proba(prep.T_test)
    return proba


def run_lr(prep: Prepared, budget, seed: int, params: dict) -> dict:
    """`params`: LogisticRegression kwargs, e.g. {"C": 100.0, "class_weight": "balanced"}."""
    idx = labelled(prep, budget, seed)
    clf = LogisticRegression(max_iter=3000, **params).fit(prep.T_train[idx], prep.y_train[idx])
    return evaluate(prep.y_test, _all_classes(prep, clf))


def run_nb(prep: Prepared, budget, seed: int, alpha: float) -> dict:
    idx = labelled(prep, budget, seed)
    clf = MultinomialNB(alpha=alpha).fit(prep.T_train[idx], prep.y_train[idx])
    return evaluate(prep.y_test, _all_classes(prep, clf))


FROZEN = data.ROOT / "configs" / "frozen.json"


def frozen() -> dict:
    cfg = json.loads(FROZEN.read_text(encoding="utf-8"))
    return {"mlp": TrainConfig(**cfg["mlp"]), "lr": cfg["lr"], "nb_alpha": cfg["nb_alpha"]}
