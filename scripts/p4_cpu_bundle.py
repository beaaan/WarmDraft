"""Part 4 CPU credibility bundle (PREREG part 4: T5c, T14, T16, Rule S2, T15-BoW, T13-diag).

Runs sequentially with max 4 CPU workers (`WARMDRAFT_WORKERS`), writing one CSV per experiment
so completed pieces are never lost. Never modifies existing results/*.csv.

Usage: uv run python scripts/p4_cpu_bundle.py [--only t5c t14 t16 s2 t15 t13]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

from experiment import write_files
from p4_perturb import apply_teencode, strip_vi_diacritics
from warmdraft import data, keywords, runner, writer
from warmdraft.budgets import BUDGETS, SEEDS
from warmdraft.features import MIN_DF, featurise
from warmdraft.metrics import evaluate
from warmdraft.model import BowMLP, TrainConfig, predict_proba, random_init, train
from warmdraft.text import ngrams, normalise, tokens

PANELS_ORIG = [
    ("vi_sms", "official"),
    ("vi_sms", "dedup_grouped"),
    ("vi_sms", "heldout_batch"),
    ("vi_ocd", "official"),
    ("sst2", "official"),
    ("ag_news", "official"),
]
PANELS_EXT = [
    ("vsfc_topic", "official"),
    ("vsmec", "official"),
    ("vihsd", "official"),
    ("banking77", "official"),
    ("dbpedia14", "official"),
]
ALL_PANELS = PANELS_ORIG + PANELS_EXT
VI_DATASETS = ("vi_sms", "vi_ocd", "vsfc_topic", "vsmec", "vihsd")
WRONG6_VI_SMS = ("<url>", "tại <url>", "truy cap", "truy cập", "lh", "lh <num>")

_CACHE: dict = {}


def _prep(name: str, scheme: str = "official"):
    key = (name, scheme)
    if key not in _CACHE:
        _CACHE[key] = runner.prepare(name, scheme)
    return _CACHE[key]


def _written(path: str, prep) -> writer.Written:
    key = ("w", path, prep.name, prep.scheme)
    if key not in _CACHE:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
        _CACHE[key] = writer.parse(rec["reply"], prep.vocab, data.SPECS[prep.name].label_names)
    return _CACHE[key]


def _train_anchored(model: BowMLP, X, y: np.ndarray, cfg: TrainConfig, seed: int, lam: float) -> BowMLP:
    """Adam training with explicit L2 penalty toward initialisation: lam * sum(||p - p0||^2)."""
    n = X.shape[0]
    if n == 0:
        return model
    init_params = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    rng = np.random.default_rng(seed)
    full = torch.from_numpy(X.toarray()) if n <= cfg.batch_size else None
    order, pos = rng.permutation(n), 0
    total = cfg.steps(n)
    model.train()
    for _ in range(total):
        if full is not None:
            xb, yb = full, yt
        else:
            if pos + cfg.batch_size > n:
                order, pos = rng.permutation(n), 0
            idx = order[pos : pos + cfg.batch_size]
            pos += cfg.batch_size
            xb, yb = torch.from_numpy(X[idx].toarray()), yt[idx]
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(xb), yb)
        if lam > 0.0:
            reg = sum(((p - p0) ** 2).sum() for p, p0 in zip(model.parameters(), init_params))
            loss = loss + lam * reg
        loss.backward()
        opt.step()
    return model


# ---------------------------------------------------------------------------
# 1. T5c: Default-regularised TF-IDF + LR (C in {0.1, 1.0, 10.0})
# ---------------------------------------------------------------------------
def _job_t5c(args):
    name, scheme, C, budget, seed = args
    prep = _prep(name, scheme)
    m = runner.run_lr(prep, budget, seed, {"C": C, "class_weight": "balanced"})
    return {
        "dataset": name,
        "scheme": scheme,
        "model": f"tfidf_lr_c{C:g}",
        "C": C,
        "budget": str(budget),
        "seed": seed,
        "macro_f1": m["macro_f1"],
        "accuracy": m["accuracy"],
        "pr_auc": m["pr_auc"],
        "recall_at_5fpr": m.get("recall_at_5fpr", np.nan),
    }


def run_t5c(out_root: Path) -> None:
    out = out_root / "results" / "p4_tfidf_reg.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[T5c] {out.name} already exists, skipping.")
        return
    t0 = time.time()
    jobs = [
        (name, scheme, C, b, s)
        for name, scheme in ALL_PANELS
        for C in (0.1, 1.0, 10.0)
        for b in BUDGETS
        if b != 0
        for s in SEEDS
    ]
    print(f"[T5c] Running {len(jobs)} TF-IDF+LR jobs across 11 panels (workers={runner.MAX_WORKERS})...", flush=True)
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = list(pool.imap_unordered(_job_t5c, jobs, chunksize=8))
    df = pd.DataFrame(rows).sort_values(["dataset", "scheme", "C", "budget", "seed"])
    df.to_csv(out, index=False)
    print(f"[T5c] -> {out} ({len(df)} rows, {time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 2. T14: ViHSD clean (deduplicated & conflict-free) test sensitivity
# ---------------------------------------------------------------------------
def _job_t14_bow(args):
    arm, write, budget, seed, clean_idx = args
    prep = _prep("vihsd", "official")
    cfg = runner.frozen()["mlp"]
    idx = runner.labelled(prep, budget, seed)
    if arm == "tfidf_lr_c1":
        clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(prep.T_train[idx], prep.y_train[idx])
        proba = runner._all_classes(prep, clf)
    elif arm == "tfidf_nb":
        clf = MultinomialNB(alpha=runner.frozen()["nb_alpha"]).fit(prep.T_train[idx], prep.y_train[idx])
        proba = runner._all_classes(prep, clf)
    else:
        if arm == "random":
            model = random_init(len(prep.vocab), prep.n_classes, seed)
        else:
            w = _written(write, prep)
            if arm == "shuffled":
                w = writer.shuffled(w, prep.vocab, seed)
            elif arm == "sign_only":
                w = writer.sign_only(w)
            model = writer.build_model(w, seed)
        if str(budget) != "0":
            train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed)
        proba = predict_proba(model, prep.X_test)
    m_full = evaluate(prep.y_test, proba)
    m_clean = evaluate(prep.y_test[clean_idx], proba[clean_idx])
    return {
        "source": "bow",
        "arm": arm,
        "write": Path(write).stem if write else "",
        "budget": str(budget),
        "seed": seed,
        "full_f1": m_full["macro_f1"],
        "clean_f1": m_clean["macro_f1"],
        "full_acc": m_full["accuracy"],
        "clean_acc": m_clean["accuracy"],
        "full_pr_auc": m_full["pr_auc"],
        "clean_pr_auc": m_clean["pr_auc"],
    }


def run_t14(out_root: Path) -> None:
    out = out_root / "results" / "p4_vihsd_clean.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[T14] {out.name} already exists, skipping.")
        return
    t0 = time.time()
    sp = data.load("vihsd", "official")
    prep = runner.prepare("vihsd", "official")
    tr_norm = [normalise(t) for t in sp.train["text"].tolist()]
    te_norm = [normalise(t) for t in sp.test["text"].tolist()]
    tr_set = set(tr_norm)

    # Texts with conflicting labels anywhere in train+test
    lbls_by_text: dict[str, set[int]] = {}
    for t, y in zip(tr_norm, prep.y_train):
        lbls_by_text.setdefault(t, set()).add(int(y))
    for t, y in zip(te_norm, prep.y_test):
        lbls_by_text.setdefault(t, set()).add(int(y))
    conflicts = {t for t, ys in lbls_by_text.items() if len(ys) > 1}

    overlap_mask = np.array([t in tr_set for t in te_norm], dtype=bool)
    conflict_mask = np.array([t in conflicts for t in te_norm], dtype=bool)
    clean_mask = (~overlap_mask) & (~conflict_mask)
    clean_idx = np.flatnonzero(clean_mask)
    print(
        f"[T14] ViHSD test n={len(te_norm)}, overlap={overlap_mask.sum()} ({overlap_mask.mean():.1%}), "
        f"conflict={conflict_mask.sum()}, clean={len(clean_idx)} ({clean_mask.mean():.1%})",
        flush=True,
    )

    writes = [str(p) for p in write_files("vihsd")]
    jobs = []
    for b in (0, 8, 16, 64, 256, "all"):
        for s in SEEDS:
            if b != 0:
                jobs.append(("random", "", b, s, clean_idx))
                jobs.append(("tfidf_lr_c1", "", b, s, clean_idx))
                jobs.append(("tfidf_nb", "", b, s, clean_idx))
            else:
                jobs.append(("random", "", b, s, clean_idx))
            for w in writes:
                for arm in ("written", "shuffled", "sign_only"):
                    jobs.append((arm, w, b, s, clean_idx))
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = list(pool.imap_unordered(_job_t14_bow, jobs, chunksize=8))

    # Re-score saved T10/T11/T12 probabilities on exact same clean_idx
    proba_root = data.ROOT / "runs" / "proba"
    for s in range(6):
        wstem = Path(writes[s]).stem
        for b in (16, 64, 256):
            hp = proba_root / "hybrid" / f"vihsd__{b}__{s}.npz"
            if hp.exists():
                z = np.load(hp)
                for arm in ("W", "E", "F", "R"):
                    p = z[arm].astype(np.float64)
                    mf, mc = evaluate(prep.y_test, p), evaluate(prep.y_test[clean_idx], p[clean_idx])
                    rows.append({
                        "source": "hybrid", "arm": arm, "write": wstem, "budget": str(b), "seed": s,
                        "full_f1": mf["macro_f1"], "clean_f1": mc["macro_f1"],
                        "full_acc": mf["accuracy"], "clean_acc": mc["accuracy"],
                        "full_pr_auc": mf["pr_auc"], "clean_pr_auc": mc["pr_auc"],
                    })
        for src, folder in (("distill", "distill"), ("distill_shuffled", "distill_shuffled")):
            dp = proba_root / folder / f"vihsd__{s}.npz"
            if dp.exists():
                z = np.load(dp)
                for k in z.files:
                    p = z[k].astype(np.float64)
                    arm = "W0" if k == "W0" else ("S" if src == "distill_shuffled" else "D")
                    b = "0" if k == "W0" else k[1:]
                    mf, mc = evaluate(prep.y_test, p), evaluate(prep.y_test[clean_idx], p[clean_idx])
                    rows.append({
                        "source": src, "arm": arm, "write": wstem, "budget": b, "seed": s,
                        "full_f1": mf["macro_f1"], "clean_f1": mc["macro_f1"],
                        "full_acc": mf["accuracy"], "clean_acc": mc["accuracy"],
                        "full_pr_auc": mf["pr_auc"], "clean_pr_auc": mc["pr_auc"],
                    })

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    # Also persist clean mask metadata
    meta = {
        "n_test": int(len(te_norm)),
        "n_overlap": int(overlap_mask.sum()),
        "n_conflict_rows": int(conflict_mask.sum()),
        "n_conflict_texts": int(len(conflicts)),
        "n_clean": int(len(clean_idx)),
    }
    (out_root / "results" / "p4_vihsd_clean_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[T14] -> {out} ({len(df)} rows, {time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 3. T16: VI SMS <url> causal ablation + Prior regularisation across 11 panels
# ---------------------------------------------------------------------------
def _job_t16(args):
    mode, name, scheme, variant, write, budget, seed = args
    prep = _prep(name, scheme)
    cfg = runner.frozen()["mlp"]
    idx = runner.labelled(prep, budget, seed)
    w = _written(write, prep)
    model = writer.build_model(w, seed)

    if mode == "url":
        if variant == "no_url":
            if "<url>" in prep.vocab.index:
                with torch.no_grad():
                    model.hidden.weight[:, prep.vocab.index["<url>"]] = 0.0
        elif variant == "no_wrong6":
            with torch.no_grad():
                for t in WRONG6_VI_SMS:
                    if t in prep.vocab.index:
                        model.hidden.weight[:, prep.vocab.index[t]] = 0.0
        if str(budget) != "0":
            c = cfg
            if variant == "fast_unlearn":
                c = dataclasses.replace(cfg, lr=cfg.lr * 3.0, min_steps=cfg.min_steps * 4, epochs=cfg.epochs * 4)
            train(model, prep.X_train[idx], prep.y_train[idx], c, seed)
    else:
        if variant == "written_base":
            train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed)
        elif variant == "anchor_0.01":
            _train_anchored(model, prep.X_train[idx], prep.y_train[idx], cfg, seed, lam=0.01)
        elif variant == "anchor_0.1":
            _train_anchored(model, prep.X_train[idx], prep.y_train[idx], cfg, seed, lam=0.1)
        elif variant == "gentle_x4":
            c = dataclasses.replace(cfg, lr=cfg.lr * 0.1, min_steps=cfg.min_steps * 4, epochs=cfg.epochs * 4)
            train(model, prep.X_train[idx], prep.y_train[idx], c, seed)
        elif variant == "fast_x4":
            c = dataclasses.replace(cfg, lr=cfg.lr * 3.0, min_steps=cfg.min_steps * 4, epochs=cfg.epochs * 4)
            train(model, prep.X_train[idx], prep.y_train[idx], c, seed)

    m = evaluate(prep.y_test, predict_proba(model, prep.X_test))
    return {
        "mode": mode,
        "dataset": name,
        "scheme": scheme,
        "variant": variant,
        "write": Path(write).stem,
        "budget": str(budget),
        "seed": seed,
        "macro_f1": m["macro_f1"],
        "accuracy": m["accuracy"],
        "pr_auc": m["pr_auc"],
        "recall_at_5fpr": m.get("recall_at_5fpr", np.nan),
    }


def run_t16(out_root: Path) -> None:
    out = out_root / "results" / "p4_prior_reg.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[T16] {out.name} already exists, skipping.")
        return
    t0 = time.time()
    jobs = []
    # Part A: VI SMS causal <url> & wrong-prior ablation
    vi_writes = [str(p) for p in write_files("vi_sms")]
    for scheme in ("official", "dedup_grouped", "heldout_batch"):
        for variant in ("written_base", "no_url", "no_wrong6", "fast_unlearn"):
            for b in (0, 8, 16, 64, 256, "all"):
                if variant == "fast_unlearn" and b == 0:
                    continue
                for w in vi_writes:
                    for s in SEEDS:
                        jobs.append(("url", "vi_sms", scheme, variant, w, b, s))
    # Part B: Prior regularisation across all 11 panels
    for name, scheme in ALL_PANELS:
        ws = [str(p) for p in write_files(name)]
        for variant in ("written_base", "anchor_0.01", "anchor_0.1", "gentle_x4", "fast_x4"):
            for b in (16, 64, 256):
                for w in ws:
                    for s in SEEDS:
                        jobs.append(("prior_reg", name, scheme, variant, w, b, s))
    print(f"[T16] Running {len(jobs)} prior-reg / <url> ablation jobs (workers={runner.MAX_WORKERS})...", flush=True)
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = list(pool.imap_unordered(_job_t16, jobs, chunksize=16))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"[T16] -> {out} ({len(df)} rows, {time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 4. Rule S2: Class-safe adaptive selection (W@0 zero-leakage eval vs random CV)
# ---------------------------------------------------------------------------
def _job_s2(args):
    name, scheme, write, budget, seed = args
    prep = _prep(name, scheme)
    cfg = runner.frozen()["mlp"]
    idx = runner.labelled(prep, budget, seed)
    first = idx[:16]
    y16 = prep.y_train[first]

    # Zero-label W@0 never saw `first`, so evaluating it on all 16 labels has zero leakage
    w = _written(write, prep)
    m_w0 = writer.build_model(w, seed)
    pred_w0 = predict_proba(m_w0, prep.X_train[first]).argmax(1)
    f1_w0 = float(f1_score(y16, pred_w0, average="macro", zero_division=0))

    # Random start evaluated via 4-fold CV on `first` (stratified if min_count >= 2, else KFold)
    counts = np.bincount(y16)
    pos_counts = counts[counts > 0]
    if len(pos_counts) >= 2 and int(pos_counts.min()) >= 2:
        k = min(4, int(pos_counts.min()))
        splitter = StratifiedKFold(k, shuffle=True, random_state=seed).split(first, y16)
    else:
        splitter = KFold(4, shuffle=True, random_state=seed).split(first)
    oof_pred = np.empty_like(y16)
    for tr, va in splitter:
        mr = random_init(len(prep.vocab), prep.n_classes, seed)
        train(mr, prep.X_train[first[tr]], y16[tr], cfg, seed)
        oof_pred[va] = predict_proba(mr, prep.X_train[first[va]]).argmax(1)
    f1_rand = float(f1_score(y16, oof_pred, average="macro", zero_division=0))

    pick_written = f1_w0 > f1_rand
    model = writer.build_model(w, seed) if pick_written else random_init(len(prep.vocab), prep.n_classes, seed)
    train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed)
    m = evaluate(prep.y_test, predict_proba(model, prep.X_test))
    return {
        "dataset": name,
        "scheme": scheme,
        "write": Path(write).stem,
        "budget": str(budget),
        "seed": seed,
        "chosen": "written" if pick_written else "random",
        "val_w0_f1": f1_w0,
        "val_rand_f1": f1_rand,
        "macro_f1": m["macro_f1"],
        "accuracy": m["accuracy"],
        "pr_auc": m["pr_auc"],
    }


def run_s2(out_root: Path) -> None:
    out = out_root / "results" / "p4_rule_s2.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[Rule S2] {out.name} already exists, skipping.")
        return
    t0 = time.time()
    jobs = []
    for name, scheme in ALL_PANELS:
        ws = [str(p) for p in write_files(name)]
        for b in (16, 64, 256, "all"):
            for w in ws:
                for s in SEEDS:
                    jobs.append((name, scheme, w, b, s))
    print(f"[Rule S2] Running {len(jobs)} class-safe selection jobs...", flush=True)
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = list(pool.imap_unordered(_job_s2, jobs, chunksize=16))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"[Rule S2] -> {out} ({len(df)} rows, {time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 5. T15-BoW: Vietnamese diacritic-stripping & teencode robustness
# ---------------------------------------------------------------------------
def _job_t15_bow(args):
    name, arm, write, budget, seed = args
    prep = _prep(name, "official")
    # Build perturbed test matrices once per process per dataset
    pkey = ("pert_X", name)
    if pkey not in _CACHE:
        sp = data.load(name, "official")
        te_orig = sp.test["text"].tolist()
        te_nodiac = [strip_vi_diacritics(t) for t in te_orig]
        te_teen = [apply_teencode(t) for t in te_orig]
        tfidf = TfidfVectorizer(analyzer=ngrams, min_df=MIN_DF, sublinear_tf=True, dtype=np.float32).fit(
            data.vocab_pool(name)
        )
        _CACHE[pkey] = {
            "orig": (prep.X_test, prep.T_test),
            "nodiac": (featurise(te_nodiac, prep.vocab), tfidf.transform(te_nodiac).tocsr()),
            "teencode": (featurise(te_teen, prep.vocab), tfidf.transform(te_teen).tocsr()),
        }
    pert = _CACHE[pkey]
    cfg = runner.frozen()["mlp"]
    idx = runner.labelled(prep, budget, seed)

    rows = []
    if arm == "tfidf_lr_c1":
        clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(prep.T_train[idx], prep.y_train[idx])
        for pname, (_, T_te) in pert.items():
            proba = np.zeros((T_te.shape[0], prep.n_classes), dtype=np.float64)
            proba[:, clf.classes_] = clf.predict_proba(T_te)
            m = evaluate(prep.y_test, proba)
            rows.append({"dataset": name, "arm": arm, "write": "", "budget": str(budget), "seed": seed,
                         "perturb": pname, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
    elif arm == "tfidf_nb":
        clf = MultinomialNB(alpha=runner.frozen()["nb_alpha"]).fit(prep.T_train[idx], prep.y_train[idx])
        for pname, (_, T_te) in pert.items():
            proba = np.zeros((T_te.shape[0], prep.n_classes), dtype=np.float64)
            proba[:, clf.classes_] = clf.predict_proba(T_te)
            m = evaluate(prep.y_test, proba)
            rows.append({"dataset": name, "arm": arm, "write": "", "budget": str(budget), "seed": seed,
                         "perturb": pname, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
    else:
        if arm == "random":
            model = random_init(len(prep.vocab), prep.n_classes, seed)
        else:
            model = writer.build_model(_written(write, prep), seed)
        if str(budget) != "0":
            train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed)
        for pname, (X_te, _) in pert.items():
            m = evaluate(prep.y_test, predict_proba(model, X_te))
            rows.append({"dataset": name, "arm": arm, "write": Path(write).stem if write else "",
                         "budget": str(budget), "seed": seed, "perturb": pname,
                         "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
    return rows


def run_t15_bow(out_root: Path) -> None:
    out = out_root / "results" / "p4_vi_robust_bow.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[T15-BoW] {out.name} already exists, skipping.")
        return
    t0 = time.time()
    jobs = []
    for name in VI_DATASETS:
        ws = [str(p) for p in write_files(name)]
        for s in SEEDS:
            jobs.append((name, "random", "", 64, s))
            jobs.append((name, "tfidf_lr_c1", "", 64, s))
            jobs.append((name, "tfidf_nb", "", 64, s))
            for w in ws:
                jobs.append((name, "written", w, 0, s))
                jobs.append((name, "written", w, 64, s))
    print(f"[T15-BoW] Running {len(jobs)} Vietnamese perturbation jobs...", flush=True)
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        nested = list(pool.imap_unordered(_job_t15_bow, jobs, chunksize=8))
    rows = [r for sub in nested for r in sub]
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"[T15-BoW] -> {out} ({len(df)} rows, {time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 6. T13-diag: Offline contraction-fix & vocabulary-OOV diagnostic
# ---------------------------------------------------------------------------
_CONTRACTION_FIX = {
    "cant": ("can", "t"),
    "wont": ("won", "t"),
    "dont": ("don", "t"),
    "didnt": ("didn", "t"),
    "doesnt": ("doesn", "t"),
    "isnt": ("isn", "t"),
    "arent": ("aren", "t"),
    "wasnt": ("wasn", "t"),
    "werent": ("weren", "t"),
    "hasnt": ("hasn", "t"),
    "havent": ("haven", "t"),
    "hadnt": ("hadn", "t"),
    "shouldnt": ("shouldn", "t"),
    "couldnt": ("couldn", "t"),
    "wouldnt": ("wouldn", "t"),
    "ive": ("i", "ve"),
    "im": ("i", "m"),
    "id": ("i", "d"),
    "ill": ("i", "ll"),
    "youve": ("you", "ve"),
    "youre": ("you", "re"),
    "theyre": ("they", "re"),
    "thats": ("that", "s"),
    "whats": ("what", "s"),
    "wheres": ("where", "s"),
    "its": ("it", "s"),
}


def run_t13_diag(out_root: Path) -> None:
    out = out_root / "results" / "p4_t13_diag.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[T13-diag] {out.name} already exists, skipping.")
        return
    t0 = time.time()
    kw_dir = data.ROOT / "keywords"
    rows = []
    for name in data.EVAL_DATASETS:
        spec = data.SPECS[name]
        sp = data.load(name, "official")
        prep = runner.prepare(name, "official")
        texts = sp.test["text"].tolist()
        y = prep.y_test
        vocab_terms = set(prep.vocab.terms)
        # Precompute all 1..3-grams occurring anywhere in test
        test_grams: set[tuple[str, ...]] = set()
        for t in texts:
            toks = tokens(t)
            for k in range(1, 4):
                for j in range(len(toks) - k + 1):
                    test_grams.add(tuple(toks[j : j + k]))

        for f in sorted(kw_dir.glob(f"{name}/*_[0-9]*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            if rec.get("status") != "ok":
                continue
            rules = keywords.parse(rec["reply"], spec.label_names)
            raw_obj = writer.extract_json(rec["reply"])

            # Count silently dropped (>3 token), dead contractions, OOV in test, in 2k vocab
            n_raw, n_dropped, n_contr = 0, 0, 0
            fixed_kws: list[list[tuple[str, ...]]] = []
            for cname in spec.label_names:
                c_fixed = set()
                for w_str in raw_obj["keywords"][cname]:
                    n_raw += 1
                    toks = tokens(w_str)
                    if not (1 <= len(toks) <= keywords.MAX_WORDS):
                        n_dropped += 1
                    else:
                        c_fixed.add(tuple(toks))
                    # Expand unspaced contractions
                    exp = []
                    hit_c = False
                    for tk in toks:
                        if tk in _CONTRACTION_FIX:
                            exp.extend(_CONTRACTION_FIX[tk])
                            hit_c = True
                        else:
                            exp.append(tk)
                    if hit_c:
                        n_contr += 1
                        if 1 <= len(exp) <= 4:
                            c_fixed.add(tuple(exp))
                fixed_kws.append(list(c_fixed))

            all_parsed = [p for ps in rules.keywords for p in ps]
            n_parsed = len(all_parsed)
            n_in_test = sum(p in test_grams for p in all_parsed)
            n_in_vocab = sum(" ".join(p) in vocab_terms for p in all_parsed)

            pred_orig = keywords.predict(rules, texts)
            f1_orig = evaluate(y, np.eye(len(spec.label_names))[pred_orig])["macro_f1"]

            # Predict with fixed contractions (allowing up to 4-grams for expanded contractions)
            rank = np.empty(len(rules.priority), dtype=np.int64)
            rank[rules.priority] = np.arange(len(rules.priority))
            pred_fix = np.empty(len(texts), dtype=np.int64)
            for i, t in enumerate(texts):
                toks = tokens(t)
                grams = {tuple(toks[j : j + k]) for k in range(1, 5) for j in range(len(toks) - k + 1)}
                scores = np.array([sum(p in grams for p in ps) for ps in fixed_kws])
                if scores.max() == 0:
                    pred_fix[i] = rules.default
                else:
                    tied = np.flatnonzero(scores == scores.max())
                    pred_fix[i] = tied[np.argmin(rank[tied])]
            f1_fix = evaluate(y, np.eye(len(spec.label_names))[pred_fix])["macro_f1"]

            rows.append({
                "dataset": name,
                "write": f.stem,
                "llm": rec["llm"],
                "n_raw": n_raw,
                "n_parsed": n_parsed,
                "n_dropped_gt3": n_dropped,
                "n_contractions": n_contr,
                "oov_test_rate": 1.0 - (n_in_test / max(1, n_parsed)),
                "in_2k_vocab_rate": n_in_vocab / max(1, n_parsed),
                "f1_orig": f1_orig,
                "f1_contr_fixed": f1_fix,
                "delta_contr_fix": f1_fix - f1_orig,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"[T13-diag] -> {out} ({len(df)} rows, {time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=["t5c", "t14", "t16", "s2", "t15", "t13"], default=None)
    ap.add_argument("--out-dir", type=Path, default=data.ROOT)
    a = ap.parse_args()
    steps = a.only or ["t13", "t14", "t5c", "t16", "s2", "t15"]
    dispatch = {
        "t13": run_t13_diag,
        "t14": run_t14,
        "t5c": run_t5c,
        "t16": run_t16,
        "s2": run_s2,
        "t15": run_t15_bow,
    }
    for s in steps:
        dispatch[s](a.out_dir)


if __name__ == "__main__":
    main()
