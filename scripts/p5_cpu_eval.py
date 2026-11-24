"""Phase 5 CPU experiments: T17 (Gemini 4 Neon 3rd family + cross-family ensemble),
T18 (WarmDraft-Comp compositional ReLU circuits & T6), and T20a (Vietnamese bigram diacritic cloning).

Keeps all historical results/*.csv untouched; writes:
  - results/p5_neon_main.csv
  - results/p5_ensemble.csv
  - results/p5_comp_t6.csv
  - results/p5_comp.csv
  - results/p5_vi_diac_cpu.csv
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from p4_perturb import apply_teencode, strip_vi_diacritics
from warmdraft import data, runner, writer
from warmdraft.budgets import BUDGETS, SEEDS
from warmdraft.features import Vocab
from warmdraft.metrics import evaluate
from warmdraft.model import predict_proba, train
from warmdraft.text import has_vi_diacritics, ngrams

WRITES_ORIG = data.ROOT / "writes"
WRITES_P5 = data.ROOT / "writes_p5"
WRITES_COMP = data.ROOT / "writes_p5_comp"
COMP_DS = ("vi_sms", "vi_ocd", "sst2", "vsmec", "vihsd")
VI_DS = ("vi_sms", "vi_ocd", "vsfc_topic", "vsmec", "vihsd")
PANELS_11 = (
    [("vi_sms", s) for s in ("official", "dedup_grouped", "heldout_batch")]
    + [(d, "official") for d in data.EVAL_DATASETS if d != "vi_sms"]
)


def ok_writes(base: Path, ds: str, prefix: str) -> list[Path]:
    files = sorted((base / ds).glob(f"{prefix}_[0-9]*.json"))
    return [f for f in files if json.loads(f.read_text(encoding="utf-8")).get("status") == "ok"]


# --------------------------------------------------------------------------- T17a: Neon main grid

def _run_t17a_panel(args):
    ds, scheme = args
    runner.single_thread()
    cfg = runner.frozen()["mlp"]
    prep = runner.prepare(ds, scheme)
    spec = data.SPECS[ds]
    ws = ok_writes(WRITES_P5, ds, "neon")
    rows = []
    for wf in ws:
        rec = json.loads(wf.read_text(encoding="utf-8"))
        w0 = writer.parse(rec["reply"], prep.vocab, spec.label_names)
        for seed in SEEDS:
            arms = {
                "written": (w0, False),
                "shuffled": (writer.shuffled(w0, prep.vocab, seed), False),
                "sign_only": (writer.sign_only(w0), False),
                "frozen_head": (w0, True),
            }
            for arm, (w, freeze) in arms.items():
                for b in BUDGETS:
                    if arm == "frozen_head" and b == 0:
                        continue
                    model = writer.build_model(w, seed)
                    if b != 0:
                        idx = runner.labelled(prep, b, seed)
                        train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed, freeze_hidden=freeze)
                    p = predict_proba(model, prep.X_test)
                    m = evaluate(prep.y_test, p)
                    rows.append({
                        "dataset": ds, "scheme": scheme, "arm": arm, "budget": str(b),
                        "seed": seed, "write": wf.stem, "family": "neon",
                        "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"],
                        "accuracy": m["accuracy"], "recall_at_5fpr": m.get("recall_at_5fpr", float("nan")),
                    })
    return rows


def run_t17a(workers: int) -> None:
    t0 = time.time()
    out = data.ROOT / "results" / "p5_neon_main.csv"
    with Pool(workers) as pool:
        parts = pool.map(_run_t17a_panel, PANELS_11)
    df = pd.DataFrame([r for part in parts for r in part])
    df.to_csv(out, index=False)
    print(f"[T17a] Saved {out} ({len(df)} rows) in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------- T17b: Cross-family ensemble

def _run_t17b_ds(ds: str):
    runner.single_thread()
    cfg = runner.frozen()["mlp"]
    prep = runner.prepare(ds, "official")
    spec = data.SPECS[ds]
    fams = {
        "opus": ok_writes(WRITES_ORIG, ds, "opus")[:3],
        "astra": ok_writes(WRITES_ORIG, ds, "astra")[:3],
        "neon": ok_writes(WRITES_P5, ds, "neon")[:3],
    }
    parsed = {
        f: [writer.parse(json.loads(wf.read_text(encoding="utf-8"))["reply"], prep.vocab, spec.label_names) for wf in wfs]
        for f, wfs in fams.items()
    }
    budgets = (0, 8, 16, 64, 256)
    rows = []
    for seed in SEEDS:
        for b in budgets:
            idx = None if b == 0 else runner.labelled(prep, b, seed)
            probs: dict[str, list[np.ndarray]] = {f: [] for f in fams}
            for f, wlist in parsed.items():
                for w in wlist:
                    model = writer.build_model(w, seed)
                    if idx is not None:
                        train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed)
                    probs[f].append(predict_proba(model, prep.X_test))

            # Single mean (average of 9 individual evaluations)
            for f in ("opus", "astra", "neon"):
                for k, p in enumerate(probs[f]):
                    m = evaluate(prep.y_test, p)
                    rows.append({
                        "dataset": ds, "budget": str(b), "seed": seed,
                        "group": "single", "sub": f"{f}_{k+1}",
                        "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"],
                    })
                # Within-family 3-draft ensemble
                p_same = np.mean(probs[f], axis=0)
                m = evaluate(prep.y_test, p_same)
                rows.append({
                    "dataset": ds, "budget": str(b), "seed": seed,
                    "group": "same3", "sub": f"same3_{f}",
                    "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"],
                })

            # 3 disjoint cross-family triplets (opus_k, astra_k, neon_k)
            for k in range(3):
                p_cross = (probs["opus"][k] + probs["astra"][k] + probs["neon"][k]) / 3.0
                m = evaluate(prep.y_test, p_cross)
                rows.append({
                    "dataset": ds, "budget": str(b), "seed": seed,
                    "group": "cross3", "sub": f"cross3_{k+1}",
                    "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"],
                })

            # Full 9-draft 3-family ensemble
            all_p = probs["opus"] + probs["astra"] + probs["neon"]
            m = evaluate(prep.y_test, np.mean(all_p, axis=0))
            rows.append({
                "dataset": ds, "budget": str(b), "seed": seed,
                "group": "ens9", "sub": "ens9_all",
                "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"],
            })
    return rows


def run_t17b(workers: int) -> None:
    t0 = time.time()
    out = data.ROOT / "results" / "p5_ensemble.csv"
    with Pool(workers) as pool:
        parts = pool.map(_run_t17b_ds, list(data.EVAL_DATASETS))
    df = pd.DataFrame([r for part in parts for r in part])
    df.to_csv(out, index=False)
    print(f"[T17b] Saved {out} ({len(df)} rows) in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------- T18: Compositional ReLU circuits & T6

def _t6_eval_write(w: writer.Written, X_test: sp.csr_matrix, y_test: np.ndarray, seed: int) -> tuple[float, float]:
    """Exact Part-3 T6 formula: f(x) vs K(x) = f(0) + sum_j x_j [f(e_j) - f(0)]."""
    model = writer.build_model(w, seed)
    model.eval()
    V = X_test.shape[1]
    with torch.no_grad():
        x_dense = torch.from_numpy(X_test.toarray())
        logits_net = model(x_dense).numpy()
        zero = torch.zeros((1, V), dtype=torch.float32)
        f0 = model(zero).numpy()[0]  # (C,)
        eye = torch.eye(V, dtype=torch.float32)
        fe = model(eye).numpy()      # (V, C)
        delta = fe - f0[None, :]     # (V, C)
        logits_add = f0[None, :] + X_test.dot(delta)
    p_net = np.exp(logits_net - logits_net.max(1, keepdims=True))
    p_net /= p_net.sum(1, keepdims=True)
    p_add = np.exp(logits_add - logits_add.max(1, keepdims=True))
    p_add /= p_add.sum(1, keepdims=True)
    return evaluate(y_test, p_net)["macro_f1"], evaluate(y_test, p_add)["macro_f1"]


def _run_t18_ds(ds: str):
    runner.single_thread()
    cfg = runner.frozen()["mlp"]
    spec = data.SPECS[ds]
    prep_off = runner.prepare(ds, "official")

    groups = {
        "opus": ok_writes(WRITES_ORIG, ds, "opus")[:3],
        "astra": ok_writes(WRITES_ORIG, ds, "astra")[:3],
        "neon_std": ok_writes(WRITES_P5, ds, "neon")[:3],
        "neon_comp": ok_writes(WRITES_COMP, ds, "neon_comp")[:3],
    }

    # 1. Exact T6 non-linearity gap over 20 noise seeds (20..39)
    t6_rows = []
    for gname, wfs in groups.items():
        for wf in wfs:
            rec = json.loads(wf.read_text(encoding="utf-8"))
            w = writer.parse(rec["reply"], prep_off.vocab, spec.label_names)
            n_neg_b = int((w.b1 <= -0.4).sum())
            n_neg_w = int((w.W1 < 0).sum())
            for seed in range(20, 40):
                f_net, f_add = _t6_eval_write(w, prep_off.X_test, prep_off.y_test, seed)
                t6_rows.append({
                    "dataset": ds, "group": gname, "write": wf.stem, "seed": seed,
                    "f1_network": f_net, "f1_additive": f_add, "delta_t6": f_net - f_add,
                    "n_neg_bias": n_neg_b, "n_neg_weights": n_neg_w,
                })

    # 2. Full budget curves (neon_std vs neon_comp; all 3 splits for vi_sms)
    schemes = ("official", "dedup_grouped", "heldout_batch") if ds == "vi_sms" else ("official",)
    budgets = (0, 8, 16, 64, 256, "all")
    main_rows = []
    for scheme in schemes:
        prep = runner.prepare(ds, scheme)
        for gname in ("neon_std", "neon_comp"):
            for wf in groups[gname]:
                rec = json.loads(wf.read_text(encoding="utf-8"))
                w = writer.parse(rec["reply"], prep.vocab, spec.label_names)
                for seed in SEEDS:
                    for b in budgets:
                        model = writer.build_model(w, seed)
                        if b != 0:
                            idx = runner.labelled(prep, b, seed)
                            train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed)
                        p = predict_proba(model, prep.X_test)
                        m = evaluate(prep.y_test, p)
                        main_rows.append({
                            "dataset": ds, "scheme": scheme, "group": gname,
                            "write": wf.stem, "budget": str(b), "seed": seed,
                            "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"],
                            "accuracy": m["accuracy"],
                            "recall_at_5fpr": m.get("recall_at_5fpr", float("nan")),
                        })
    return t6_rows, main_rows


def run_t18(workers: int) -> None:
    t0 = time.time()
    with Pool(workers) as pool:
        parts = pool.map(_run_t18_ds, list(COMP_DS))
    df_t6 = pd.DataFrame([r for t6, _ in parts for r in t6])
    df_main = pd.DataFrame([r for _, mn in parts for r in mn])
    df_t6.to_csv(data.ROOT / "results" / "p5_comp_t6.csv", index=False)
    df_main.to_csv(data.ROOT / "results" / "p5_comp.csv", index=False)
    print(f"[T18] Saved p5_comp_t6.csv ({len(df_t6)} rows) & p5_comp.csv ({len(df_main)} rows) in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------- T20a: Vietnamese Bigram Diacritic Cloning (CPU)

def _build_clone_map(vocab: Vocab, written_cols: np.ndarray, mode: str) -> tuple[dict[str, list[int]], int, int]:
    """Map diacritic-stripped strings of accented written terms to their original vocab column indices.

    mode == 'bigram': only multi-syllable bigrams (len(t.split()) == 2) whose stripped form is not already in vocab.
    mode == 'all':    both unigrams and bigrams whose stripped form is not already in vocab.
    Returns (alias_map, n_eligible, n_colliding_keys).
    """
    existing = vocab.index
    raw_map: dict[str, list[int]] = defaultdict(list)
    n_elig = 0
    for col in written_cols:
        term = vocab.terms[int(col)]
        if not has_vi_diacritics(term):
            continue
        is_bigram = (" " in term)
        if mode == "bigram" and not is_bigram:
            continue
        stripped = strip_vi_diacritics(term).strip().lower()
        if not stripped or stripped == term or stripped in existing:
            continue
        n_elig += 1
        raw_map[stripped].append(int(col))
    n_coll = sum(1 for cols in raw_map.values() if len(cols) > 1)
    return dict(raw_map), n_elig, n_coll


def _featurise_with_aliases(texts: list[str], vocab: Vocab, alias_map: dict[str, list[int]]) -> sp.csr_matrix:
    index = vocab.index
    indptr, indices = [0], []
    for t in texts:
        cols = set()
        for g in ngrams(t):
            i = index.get(g)
            if i is not None:
                cols.add(i)
            elif g in alias_map:
                cols.update(alias_map[g])
        indices.extend(sorted(cols))
        indptr.append(len(indices))
    d = np.ones(len(indices), dtype=np.float32)
    return sp.csr_matrix(
        (d, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(len(indptr) - 1, len(vocab)),
    )


def _run_t20a_ds(ds: str):
    runner.single_thread()
    cfg = runner.frozen()["mlp"]
    split = data.load(ds, "official")
    prep = runner.prepare(ds, "official")
    spec = data.SPECS[ds]
    test_orig = split.test["text"].tolist()
    test_regimes = {
        "orig": test_orig,
        "teencode": [apply_teencode(t) for t in test_orig],
        "nodiac": [strip_vi_diacritics(t) for t in test_orig],
    }

    writes = (
        ok_writes(WRITES_ORIG, ds, "opus")[:3]
        + ok_writes(WRITES_ORIG, ds, "astra")[:3]
        + ok_writes(WRITES_P5, ds, "neon")[:3]
    )

    rows = []
    for wf in writes:
        rec = json.loads(wf.read_text(encoding="utf-8"))
        w = writer.parse(rec["reply"], prep.vocab, spec.label_names)
        written_cols = np.flatnonzero((w.W1 != 0).any(axis=0))
        maps = {
            "base": ({}, 0, 0),
            "clone_bigram": _build_clone_map(prep.vocab, written_cols, "bigram"),
            "clone_all": _build_clone_map(prep.vocab, written_cols, "all"),
        }
        # Pre-featurise test regimes per alias mode for this write
        X_tests = {
            mode: {reg: _featurise_with_aliases(txts, prep.vocab, amap) for reg, txts in test_regimes.items()}
            for mode, (amap, _, _) in maps.items()
        }
        fam = wf.stem.split("_")[0]
        for seed in SEEDS:
            for b in (0, 64):
                model = writer.build_model(w, seed)
                if b != 0:
                    idx = runner.labelled(prep, b, seed)
                    train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed)
                for mode, (_, n_elig, n_coll) in maps.items():
                    for reg in ("orig", "teencode", "nodiac"):
                        p = predict_proba(model, X_tests[mode][reg])
                        m = evaluate(prep.y_test, p)
                        rows.append({
                            "dataset": ds, "family": fam, "write": wf.stem,
                            "budget": str(b), "seed": seed, "mode": mode, "regime": reg,
                            "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                            "n_cloned": n_elig, "n_colliding_keys": n_coll,
                        })
    return rows


def run_t20a(workers: int) -> None:
    t0 = time.time()
    out = data.ROOT / "results" / "p5_vi_diac_cpu.csv"
    with Pool(workers) as pool:
        parts = pool.map(_run_t20a_ds, list(VI_DS))
    df = pd.DataFrame([r for part in parts for r in part])
    df.to_csv(out, index=False)
    print(f"[T20a] Saved {out} ({len(df)} rows) in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["t17a", "t17b", "t18", "t20a"],
                    choices=["t17a", "t17b", "t18", "t20a"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if "t17a" in a.tasks:
        run_t17a(a.workers)
    if "t17b" in a.tasks:
        run_t17b(a.workers)
    if "t18" in a.tasks:
        run_t18(a.workers)
    if "t20a" in a.tasks:
        run_t20a(a.workers)


if __name__ == "__main__":
    main()
