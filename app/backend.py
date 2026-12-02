"""Backend engine for the WarmDraft interactive Gradio demo.

Loads all accepted LLM drafts across Opus, Astra, Gemini 4 Neon, and Neon-Comp
(compositional ReLU circuits), caches CPU-trained models across all arms and classic
baselines, provides Vietnamese diacritic/teencode perturbation + bigram diacritic cloning,
surgical W1 editing, smart test-example pickers, guided auto-demo scenarios, batch test
evaluation, unit/weight inspection, and saved benchmark CSV charts.

Zero live API calls.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from warmdraft import data, keywords as kw_mod, runner, writer
from warmdraft.features import MIN_DF, Vocab, featurise
from warmdraft.metrics import evaluate
from warmdraft.model import BowMLP, predict_proba, random_init, train
from warmdraft.text import has_vi_diacritics, ngrams, tokens

WRITES_DIRS: tuple[tuple[str, Path], ...] = (
    ("orig", data.ROOT / "writes"),
    ("p5", data.ROOT / "writes_p5"),
    ("comp", data.ROOT / "writes_p5_comp"),
)
KEYWORDS_DIR = data.ROOT / "keywords"
RESULTS_DIR = data.ROOT / "results"

BUDGET_CHOICES: list[str] = ["0", "8", "16", "64", "256", "all"]
VI_DATASETS: frozenset[str] = frozenset({"vi_sms", "vi_ocd", "vsfc_topic", "vsmec", "vihsd"})

WRONG6_VI_SMS: tuple[str, ...] = ("<url>", "tại <url>", "truy cap", "truy cập", "lh", "lh <num>")
REPAIR_MODES: list[str] = [
    "None (unmodified draft)",
    "Zero <url> in W1",
    "Zero top-6 carrier terms in W1",
]

PERTURB_MODES: list[str] = [
    "Original text",
    "Strip Vietnamese diacritics",
    "Teencode / SMS slang",
]
CLONE_MODES: list[str] = [
    "Off (standard vocab)",
    "Clone accented bigrams",
    "Clone all accented terms",
]

EXTRA_ARMS: list[tuple[str, str]] = [
    ("3-Family Ensemble", "ens3"),
    ("Sign-Only Control", "sign_only"),
    ("Frozen-Hidden Head", "frozen_head"),
    ("Class-Name Init", "name_init"),
    ("TF-IDF Logistic Reg.", "tfidf_lr"),
    ("Multinomial Naive Bayes", "tfidf_nb"),
    ("LLM Keyword Rules", "keyword_rules"),
]
EXTRA_ARM_LABELS: dict[str, str] = {v: k for k, v in EXTRA_ARMS}

DATASET_META: dict[str, str] = {
    "vi_sms": "VI SMS Spam/Scam (2 classes, VI)",
    "vi_ocd": "ViOCD E-Commerce Complaints (2 classes, VI)",
    "sst2": "SST-2 Movie Sentiment (2 classes, EN)",
    "ag_news": "AG News Topics (4 classes, EN)",
    "vsfc_topic": "VSFC Student Feedback Topics (4 classes, VI)",
    "vsmec": "VSMEC Social Media Emotions (7 classes, VI)",
    "vihsd": "ViHSD Hate Speech Detection (3 classes, VI)",
    "banking77": "Banking77 Customer Intents (77 classes, EN)",
    "dbpedia14": "DBpedia-14 Encyclopedia Entities (14 classes, EN)",
}

# ---------------------------------------------------------------------------
# Vietnamese test-time perturbations (mirrors scripts/p4_perturb.py)
# ---------------------------------------------------------------------------

_KEEP_RE = re.compile(r"(\[[A-Za-z_]+\]|<\w+>|https?://\S+|www\.\S+)", re.I)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

_TEENCODE_MAP: dict[str, str] = {
    "không": "ko", "khong": "ko", "được": "dc", "duoc": "dc",
    "biết": "bik", "biet": "bik", "người": "ng", "nguoi": "ng",
    "nhưng": "nhg", "nhung": "nhg", "với": "vs", "voi": "vs",
    "nhiều": "nhiu", "nhieu": "nhiu", "rồi": "r", "roi": "r",
    "mình": "mk", "minh": "mk", "bạn": "bn", "ban": "bn",
    "gì": "j", "vậy": "z", "vay": "z", "tiền": "tien",
    "nhắn": "nt", "điện": "dt", "thầy": "thay", "giảng": "giang",
    "quá": "wa", "lắm": "lm", "chưa": "ch", "thích": "thk",
    "buồn": "bun", "tuyệt": "tuyet",
}


def strip_vi_diacritics(text: str) -> str:
    """Strip Vietnamese tone/vowel diacritics (including đ -> d), preserving [MASK]/<tag>/URLs."""
    parts = _KEEP_RE.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        s = part.replace("đ", "d").replace("Đ", "D")
        s = unicodedata.normalize("NFKD", s)
        out.append("".join(ch for ch in s if unicodedata.category(ch) != "Mn"))
    return "".join(out)


def apply_teencode(text: str) -> str:
    """Deterministic Vietnamese SMS slang substitution + 50% alternating word diacritic strip."""
    parts = _KEEP_RE.split(text)
    out = []
    word_idx = 0
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue

        def _rep(m: re.Match[str]) -> str:
            nonlocal word_idx
            w = m.group(0)
            lw = unicodedata.normalize("NFC", w).lower()
            idx = word_idx
            word_idx += 1
            if lw in _TEENCODE_MAP:
                return _TEENCODE_MAP[lw]
            if idx % 2 == 0:
                return strip_vi_diacritics(w)
            return w

        out.append(_WORD_RE.sub(_rep, part))
    return "".join(out)


def transform_text(text: str, perturb: str) -> str:
    if perturb == "Strip Vietnamese diacritics":
        return strip_vi_diacritics(text)
    if perturb == "Teencode / SMS slang":
        return apply_teencode(text)
    return text


# ---------------------------------------------------------------------------
# Draft discovery & caching across writes/, writes_p5/, writes_p5_comp/
# ---------------------------------------------------------------------------

def schemes_for(dataset: str) -> list[str]:
    return list(data.SCHEMES.get(dataset, ("official",)))


@cache
def write_catalog(dataset: str) -> dict[str, Path]:
    """Map draft stem -> JSON file path for all accepted ('ok') drafts of `dataset`."""
    out: dict[str, Path] = {}
    for _, base in WRITES_DIRS:
        ds_dir = base / dataset
        if not ds_dir.exists():
            continue
        for f in sorted(ds_dir.glob("*_[0-9]*.json")):
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rec.get("status") == "ok":
                out[f.stem] = f
    return out


def write_stems(dataset: str) -> list[str]:
    cat = write_catalog(dataset)
    # Order neatly by family: opus, astra, neon, neon_comp
    def _sort_key(stem: str) -> tuple[int, str]:
        if stem.startswith("opus_"):
            return (0, stem)
        if stem.startswith("astra_"):
            return (1, stem)
        if stem.startswith("neon_comp_"):
            return (3, stem)
        if stem.startswith("neon_"):
            return (2, stem)
        return (4, stem)

    return sorted(cat.keys(), key=_sort_key)


def default_stem(dataset: str) -> str:
    stems = write_stems(dataset)
    if dataset == "vi_sms" and "opus_1" in stems:
        return "opus_1"
    for preferred in ("neon_1", "opus_1", "astra_1"):
        if preferred in stems:
            return preferred
    return stems[0]


def budget_value(budget: str | int) -> int | str:
    if str(budget) == "all":
        return "all"
    return int(budget)


def parse_mute_terms(custom_mute: str) -> tuple[str, ...]:
    if not custom_mute or not custom_mute.strip():
        return ()
    return tuple(sorted({t.strip().lower() for t in custom_mute.split(",") if t.strip()}))


def repair_terms(dataset: str, repair: str, custom_mute: str = "") -> tuple[str, ...]:
    terms: list[str] = []
    if dataset == "vi_sms":
        if repair == "Zero <url> in W1":
            terms.append("<url>")
        elif repair == "Zero top-6 carrier terms in W1":
            terms.extend(WRONG6_VI_SMS)
    terms.extend(parse_mute_terms(custom_mute))
    # Deduplicate preserving order
    return tuple(dict.fromkeys(terms))


# ---------------------------------------------------------------------------
# Dataset, Vocab, TF-IDF, Parsed Write, and Model Caches
# ---------------------------------------------------------------------------

@cache
def prep(dataset: str, scheme: str = "official") -> runner.Prepared:
    return runner.prepare(dataset, scheme)


@cache
def load_split(dataset: str, scheme: str = "official") -> data.Split:
    return data.load(dataset, scheme)


@cache
def tfidf_vectorizer(dataset: str) -> TfidfVectorizer:
    pool = data.vocab_pool(dataset)
    return TfidfVectorizer(analyzer=ngrams, min_df=MIN_DF, sublinear_tf=True, dtype=np.float32).fit(pool)


@cache
def parsed_write(dataset: str, stem: str) -> writer.Written:
    p = prep(dataset, "official")
    path = write_catalog(dataset)[stem]
    rec = json.loads(path.read_text(encoding="utf-8"))
    return writer.parse(rec["reply"], p.vocab, data.SPECS[dataset].label_names)


@cache
def clone_alias_map(dataset: str, stem: str, clone_mode: str) -> dict[str, list[int]]:
    if clone_mode == CLONE_MODES[0]:
        return {}
    mode = "bigram" if clone_mode == CLONE_MODES[1] else "all"
    p = prep(dataset, "official")
    w = parsed_write(dataset, stem)
    written_cols = np.flatnonzero((w.W1 != 0).any(axis=0))
    existing = p.vocab.index
    raw_map: dict[str, list[int]] = defaultdict(list)
    for col in written_cols:
        term = p.vocab.terms[int(col)]
        if not has_vi_diacritics(term):
            continue
        if mode == "bigram" and " " not in term:
            continue
        stripped = strip_vi_diacritics(term).strip().lower()
        if not stripped or stripped == term or stripped in existing:
            continue
        raw_map[stripped].append(int(col))
    return dict(raw_map)


def featurise_texts(texts: list[str], dataset: str, stem: str, clone_mode: str) -> tuple[sp.csr_matrix, list[tuple[str, str]]]:
    """Featurise texts with optional Vietnamese diacritic cloning.

    Returns (X_csr, cloned_hits) where cloned_hits lists (unaccented_ngram, matched_accented_term)
    for the first text (useful for inspection in the UI).
    """
    p = prep(dataset, "official")
    amap = clone_alias_map(dataset, stem, clone_mode)
    if not amap:
        return featurise(texts, p.vocab), []
    index = p.vocab.index
    indptr, indices = [0], []
    cloned_hits: list[tuple[str, str]] = []
    for idx_t, t in enumerate(texts):
        cols: set[int] = set()
        for g in ngrams(t):
            i = index.get(g)
            if i is not None:
                cols.add(i)
            elif g in amap:
                cols.update(amap[g])
                if idx_t == 0:
                    for c in amap[g]:
                        cloned_hits.append((g, p.vocab.terms[c]))
        indices.extend(sorted(cols))
        indptr.append(len(indices))
    vals = np.ones(len(indices), dtype=np.float32)
    X = sp.csr_matrix((vals, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
                      shape=(len(indptr) - 1, len(p.vocab)))
    # deduplicate hits
    cloned_hits = list(dict.fromkeys(cloned_hits))
    return X, cloned_hits


@cache
def load_mlp_arm(
    dataset: str,
    scheme: str,
    stem: str,
    arm: str,
    budget: str,
    zero_terms: tuple[str, ...] = (),
    seed: int = 0,
) -> BowMLP:
    """Build and optionally train one MLP arm (written, random, shuffled, sign_only, frozen_head, name_init)."""
    p = prep(dataset, scheme)
    b = budget_value(budget)
    freeze_hidden = (arm == "frozen_head")

    if arm == "random":
        m = random_init(len(p.vocab), p.n_classes, seed)
    elif arm == "name_init":
        w = writer.name_init(data.SPECS[dataset].label_names, p.vocab, max(16, p.n_classes))
        m = writer.build_model(w, seed)
    else:
        w = parsed_write(dataset, stem)
        if arm == "shuffled":
            w = writer.shuffled(w, p.vocab, seed)
        elif arm == "sign_only":
            w = writer.sign_only(w)
        m = writer.build_model(w, seed)
        if arm in ("written", "frozen_head") and zero_terms:
            with torch.no_grad():
                for t in zero_terms:
                    if t in p.vocab.index:
                        m.hidden.weight[:, p.vocab.index[t]] = 0.0

    if b != 0:
        idx = runner.labelled(p, b, seed)
        train(m, p.X_train[idx], p.y_train[idx], runner.frozen()["mlp"], seed, freeze_hidden=freeze_hidden)
    m.eval()
    return m


@cache
def load_classic(dataset: str, scheme: str, kind: str, budget: str, seed: int = 0):
    """Train TF-IDF LogisticRegression or MultinomialNB on the exact same labelled subset."""
    b = budget_value(budget)
    if b == 0:
        return None
    p = prep(dataset, scheme)
    idx = runner.labelled(p, b, seed)
    cfg = runner.frozen()
    if kind == "tfidf_lr":
        clf = LogisticRegression(max_iter=3000, **cfg["lr"])
    else:
        clf = MultinomialNB(alpha=cfg["nb_alpha"])
    clf.fit(p.T_train[idx], p.y_train[idx])
    return clf


@cache
def load_keyword_rules(dataset: str) -> tuple[kw_mod.Rules | None, str]:
    kw_dir = KEYWORDS_DIR / dataset
    if not kw_dir.exists():
        return None, ""
    for stem in ("opus_1", "astra_1"):
        f = kw_dir / f"{stem}.json"
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
            if rec.get("status") == "ok":
                return kw_mod.parse(rec["reply"], data.SPECS[dataset].label_names), stem
    for f in sorted(kw_dir.glob("*_[0-9]*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("status") == "ok":
            return kw_mod.parse(rec["reply"], data.SPECS[dataset].label_names), f.stem
    return None, ""


def ensemble_stems(dataset: str) -> list[str]:
    cat = write_catalog(dataset)
    chosen = []
    for pref in ("opus_1", "astra_1", "neon_1"):
        if pref in cat:
            chosen.append(pref)
    if not chosen:
        chosen = write_stems(dataset)[:3]
    return chosen


def _mlp_probs_single(m: BowMLP, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.softmax(m(x)[0], dim=0).numpy()


def predict_arm_single(
    text: str,
    dataset: str,
    scheme: str,
    stem: str,
    arm: str,
    budget: str,
    zero_terms: tuple[str, ...] = (),
    clone_mode: str = CLONE_MODES[0],
) -> tuple[np.ndarray, str]:
    """Return (probs_array, short_status_note) for one text under any supported arm."""
    p = prep(dataset, scheme)
    C = p.n_classes
    if arm == "ens3":
        stems = ensemble_stems(dataset)
        ps = []
        for s in stems:
            X, _ = featurise_texts([text], dataset, s, clone_mode)
            m = load_mlp_arm(dataset, scheme, s, "written", budget, zero_terms)
            ps.append(_mlp_probs_single(m, torch.from_numpy(X.toarray())))
        return np.mean(ps, axis=0), f"Ensemble of {', '.join(stems)}"

    if arm in ("tfidf_lr", "tfidf_nb"):
        clf = load_classic(dataset, scheme, arm, budget)
        if clf is None:
            return np.full(C, 1.0 / C, dtype=np.float64), "Needs ≥8 labels (uniform at 0)"
        vec = tfidf_vectorizer(dataset)
        T = vec.transform([text])
        proba = np.zeros(C, dtype=np.float64)
        proba[clf.classes_] = clf.predict_proba(T)[0]
        return proba, f"TF-IDF {'LR' if arm == 'tfidf_lr' else 'NB'} ({budget} labels)"

    if arm == "keyword_rules":
        rules, kw_stem = load_keyword_rules(dataset)
        if rules is None:
            return np.full(C, 1.0 / C, dtype=np.float64), "No keyword rules file"
        toks = tokens(text)
        grams = {tuple(toks[j : j + k]) for k in range(1, kw_mod.MAX_WORDS + 1) for j in range(len(toks) - k + 1)}
        scores = np.array([sum(pat in grams for pat in ps) for ps in rules.keywords], dtype=np.float64)
        if scores.sum() == 0:
            proba = np.zeros(C, dtype=np.float64)
            proba[rules.default] = 1.0
            return proba, f"Keyword rules ({kw_stem}): 0 hits → default"
        # Soft visual distribution proportional to keyword hits (exact argmax respects priority)
        pred = int(kw_mod.predict(rules, [text])[0])
        proba = scores / scores.sum()
        # Slightly bump winning tie-break class by epsilon if tied so UI argmax matches priority
        proba[pred] += 1e-6
        proba /= proba.sum()
        return proba, f"Keyword rules ({kw_stem}): {int(scores.sum())} hits"

    # Standard MLP arms
    if arm == "written":
        X, _ = featurise_texts([text], dataset, stem, clone_mode)
    else:
        X = featurise([text], p.vocab)
    m = load_mlp_arm(dataset, scheme, stem, arm, budget, zero_terms if arm in ("written", "frozen_head") else ())
    return _mlp_probs_single(m, torch.from_numpy(X.toarray())), arm


# ---------------------------------------------------------------------------
# Token attribution highlighting & detailed single-text inspection
# ---------------------------------------------------------------------------

def build_token_attribution_html(
    text: str,
    dataset: str,
    stem: str,
    model: BowMLP,
    pred_class: int,
    clone_mode: str = CLONE_MODES[0],
) -> str:
    """Compute per-matched-term linear-local contribution to the predicted class logit and render chips."""
    p = prep(dataset, "official")
    X, cloned_hits = featurise_texts([text], dataset, stem, clone_mode)
    present = np.flatnonzero(X[0].toarray()[0])
    if len(present) == 0:
        return "<div style='opacity:0.7;font-size:0.9rem;'>No vocabulary terms matched in this text.</div>"

    x_t = torch.from_numpy(X.toarray())
    with torch.no_grad():
        pre = model.hidden(x_t)[0].numpy()
        active_mask = (pre > 0).astype(np.float32)  # ReLU derivative (0 or 1)
    W1 = model.hidden.weight.detach().numpy()
    W2 = model.out.weight.detach().numpy()
    # Effective weight of each vocab term on predicted logit through active ReLU units
    eff = (W2[pred_class] * active_mask) @ W1  # shape (V,)
    labels = data.SPECS[dataset].label_names

    scored = [(p.vocab.terms[t], float(eff[t])) for t in present]
    scored.sort(key=lambda pair: -abs(pair[1]))
    top = scored[:22]
    max_abs = max((abs(v) for _, v in top), default=1.0) or 1.0

    chips = []
    for term, val in top:
        intensity = min(1.0, abs(val) / max_abs)
        alpha = 0.14 + 0.42 * intensity
        if val > 0.03:
            bg = f"rgba(16, 185, 129, {alpha:.2f})"
            border = "rgba(16, 185, 129, 0.7)"
            sign = "+"
        elif val < -0.03:
            bg = f"rgba(239, 68, 68, {alpha:.2f})"
            border = "rgba(239, 68, 68, 0.7)"
            sign = ""
        else:
            bg = "rgba(148, 163, 184, 0.14)"
            border = "rgba(148, 163, 184, 0.35)"
            sign = ""
        safe_term = term.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        chips.append(
            f"<span style='display:inline-block;margin:3px 4px;padding:3px 8px;border-radius:999px;"
            f"background:{bg};border:1px solid {border};font-size:0.84rem;font-family:monospace;'>"
            f"<b>{safe_term}</b> <span style='opacity:0.85;'>({sign}{val:.2f})</span></span>"
        )

    clone_html = ""
    if cloned_hits:
        pairs = ", ".join(
            f"<code>{a.replace('<', '&lt;')}</code>→<code>{b.replace('<', '&lt;')}</code>"
            for a, b in cloned_hits[:8]
        )
        clone_html = (
            f"<div style='margin-top:6px;font-size:0.82rem;opacity:0.85;'>"
            f"🔗 <b>Diacritic-cloned matches ({len(cloned_hits)}):</b> {pairs}</div>"
        )

    return (
        f"<div style='padding:8px 10px;border-radius:10px;border:1px solid rgba(148,163,184,0.25);'>"
        f"<div style='font-size:0.82rem;opacity:0.8;margin-bottom:4px;'>"
        f"Top matched vocabulary cues pushing toward <b>{labels[pred_class]}</b> "
        f"(<span style='color:#10b981;'>green = supports</span>, <span style='color:#ef4444;'>red = opposes</span>):</div>"
        f"<div style='line-height:1.9;'>{''.join(chips)}</div>{clone_html}</div>"
    )


def inspect_single(
    raw_text: str,
    dataset: str,
    scheme: str,
    stem: str,
    budget: str,
    repair: str,
    custom_mute: str,
    perturb: str,
    clone_mode: str,
    extra_arm: str,
    true_label_idx: int | None = None,
) -> dict[str, Any]:
    """Full inspection payload for Tab 1."""
    if not raw_text or not raw_text.strip():
        return {
            "pw": {}, "pr": {}, "ps": {}, "pe": {},
            "units_df": pd.DataFrame(), "shift_df": pd.DataFrame(),
            "note": "Paste or pick a text to classify.",
            "chips_html": "",
            "transformed_text": "",
        }

    text = transform_text(raw_text, perturb)
    p = prep(dataset, scheme)
    w0 = parsed_write(dataset, stem)
    zterms = repair_terms(dataset, repair, custom_mute)
    labels = data.SPECS[dataset].label_names

    m_w = load_mlp_arm(dataset, scheme, stem, "written", budget, zterms)
    m_r = load_mlp_arm(dataset, scheme, stem, "random", budget)
    m_s = load_mlp_arm(dataset, scheme, stem, "shuffled", budget)

    X_w, cloned_hits = featurise_texts([text], dataset, stem, clone_mode)
    X_std = featurise([text], p.vocab)
    x_w = torch.from_numpy(X_w.toarray())
    x_std = torch.from_numpy(X_std.toarray())

    pw = _mlp_probs_single(m_w, x_w)
    pr = _mlp_probs_single(m_r, x_std)
    ps = _mlp_probs_single(m_s, x_std)
    pe, extra_note = predict_arm_single(text, dataset, scheme, stem, extra_arm, budget, zterms, clone_mode)

    pred_w = int(pw.argmax())
    pred_r = int(pr.argmax())
    pred_s = int(ps.argmax())
    pred_e = int(pe.argmax())
    present = np.flatnonzero(x_w[0].numpy())

    with torch.no_grad():
        h = torch.relu(m_w.hidden(x_w))[0]
    W1 = m_w.hidden.weight.detach().numpy()
    W2 = m_w.out.weight.detach().numpy()
    W1_init = w0.W1

    unit_rows = []
    for j in np.flatnonzero(h.numpy() > 0):
        terms = sorted(present, key=lambda t: -abs(W1[j, t]))[:6]
        unit_rows.append({
            "unit": w0.unit_names[j] if j < len(w0.unit_names) else f"unit {j}",
            "activation": round(float(h[j]), 2),
            f"push toward '{labels[pred_w]}'": round(float(W2[pred_w, j] * h[j]), 2),
            "active terms (current weight; Δ vs 0-label draft)": ", ".join(
                f"{p.vocab.terms[t]} ({W1[j, t]:+.2f}; Δ{W1[j, t] - W1_init[j, t]:+.2f})"
                for t in terms if abs(W1[j, t]) > 0.05 or abs(W1_init[j, t]) > 0.05
            ),
        })
    units_df = (
        pd.DataFrame(unit_rows).sort_values(f"push toward '{labels[pred_w]}'", ascending=False, key=abs)
        if unit_rows else pd.DataFrame(columns=["unit", "activation", f"push toward '{labels[pred_w]}'", "active terms"])
    )

    shift_rows = []
    for t in present:
        j_best = int(np.argmax(np.abs(W1[:, t] - W1_init[:, t]) + 0.01 * np.abs(W1_init[:, t])))
        if abs(W1_init[j_best, t]) > 0.05 or abs(W1[j_best, t] - W1_init[j_best, t]) > 0.02:
            shift_rows.append({
                "term": p.vocab.terms[t],
                "unit": w0.unit_names[j_best] if j_best < len(w0.unit_names) else f"unit {j_best}",
                "draft weight (0 labels)": round(float(W1_init[j_best, t]), 3),
                f"current weight ({budget} labels)": round(float(W1[j_best, t]), 3),
                "Δ": round(float(W1[j_best, t] - W1_init[j_best, t]), 3),
            })
    shift_df = (
        pd.DataFrame(shift_rows).sort_values("Δ", ascending=False, key=abs).head(12)
        if shift_rows else pd.DataFrame(columns=["term", "unit", "draft weight (0 labels)", f"current weight ({budget} labels)", "Δ"])
    )

    def _badge(pred_i: int) -> str:
        if true_label_idx is None:
            return ""
        return " ✅" if pred_i == true_label_idx else " ❌"

    gt_part = f"**Ground truth:** `{labels[true_label_idx]}` · " if true_label_idx is not None else ""
    edit_part = f" · **Surgical W1 mute:** `{', '.join(zterms)}`" if zterms else ""
    perturb_part = f" · **Input:** `{perturb}`" if perturb != PERTURB_MODES[0] else ""
    clone_part = f" · **Diacritic clone:** `{clone_mode}` ({len(cloned_hits)} rescued)" if clone_mode != CLONE_MODES[0] else ""
    extra_title = EXTRA_ARM_LABELS.get(extra_arm, extra_arm)

    if present.size:
        note = (
            f"{gt_part}**{len(present)}** terms matched the {len(p.vocab)}-term vocab "
            f"(`{dataset}` / `{scheme}`, draft `{stem}`, **{budget}** labels{edit_part}{perturb_part}{clone_part}).\n\n"
            f"- **Written:** `{labels[pred_w]}` ({pw[pred_w]*100:.1f}%){_badge(pred_w)}  |  "
            f"**Random:** `{labels[pred_r]}` ({pr[pred_r]*100:.1f}%){_badge(pred_r)}  |  "
            f"**Shuffled:** `{labels[pred_s]}` ({ps[pred_s]*100:.1f}%){_badge(pred_s)}  |  "
            f"**{extra_title}:** `{labels[pred_e]}` ({pe[pred_e]*100:.1f}%){_badge(pred_e)} _({extra_note})_"
        )
    else:
        note = f"{gt_part}None of the text's terms are in the vocabulary: predictions come from biases alone."

    chips_html = build_token_attribution_html(text, dataset, stem, m_w, pred_w, clone_mode)
    to_dict = lambda arr: {lab: float(v) for lab, v in zip(labels, arr)}
    return {
        "pw": to_dict(pw),
        "pr": to_dict(pr),
        "ps": to_dict(ps),
        "pe": to_dict(pe),
        "units_df": units_df,
        "shift_df": shift_df,
        "note": note,
        "chips_html": chips_html,
        "transformed_text": text if perturb != PERTURB_MODES[0] else "",
    }


# ---------------------------------------------------------------------------
# Smart Test-Set Pickers (List, Random, WarmDraft Wins, Errors, Disagreements)
# ---------------------------------------------------------------------------

@cache
def _vi_sms_flip_indices() -> tuple[int | None, int | None]:
    """Find the two famous VI SMS carrier ham test indices that flip under surgical W1 edits."""
    split = load_split("vi_sms", "official")
    p = prep("vi_sms", "official")
    m0 = load_mlp_arm("vi_sms", "official", "opus_1", "written", "0", ())
    m1 = load_mlp_arm("vi_sms", "official", "opus_1", "written", "0", ("<url>",))
    m2 = load_mlp_arm("vi_sms", "official", "opus_1", "written", "0", WRONG6_VI_SMS)
    p0 = predict_proba(m0, p.X_test)
    p1 = predict_proba(m1, p.X_test)
    p2 = predict_proba(m2, p.X_test)
    texts = split.test["text"].tolist()
    y = p.y_test

    url_idx = next(
        (i for i, t in enumerate(texts) if y[i] == 0 and len(t) <= 340 and "https://" in t.lower()
         and p0[i, 1] > 0.5 and p1[i, 0] > 0.65),
        None,
    )
    top6_idx = next(
        (i for i, t in enumerate(texts) if y[i] == 0 and len(t) <= 340 and t.startswith("[TB]")
         and p0[i, 1] > 0.8 and p2[i, 0] > 0.8),
        None,
    )
    return url_idx, top6_idx


@cache
def curated_list_choices(dataset: str, scheme: str = "official", max_items: int = 32) -> list[tuple[str, int]]:
    """Build rich (display_label, test_row_idx) choices covering all classes + special presets."""
    split = load_split(dataset, scheme)
    labels = data.SPECS[dataset].label_names
    y = split.test["label"].to_numpy()
    texts = split.test["text"].tolist()

    chosen: list[tuple[int, str]] = []
    seen: set[int] = set()

    if dataset == "vi_sms" and scheme == "official":
        u_idx, t6_idx = _vi_sms_flip_indices()
        if u_idx is not None:
            chosen.append((u_idx, "★ URL-flip preset"))
            seen.add(u_idx)
        if t6_idx is not None:
            chosen.append((t6_idx, "★ Top-6-flip preset"))
            seen.add(t6_idx)

    rng = np.random.default_rng(42)
    classes = np.unique(y)
    per_class = max(1, (max_items - len(chosen)) // max(1, len(classes)))
    order = rng.permutation(classes) if len(classes) > max_items else classes
    for c in order:
        idxs = np.flatnonzero(y == c)
        if len(idxs) == 0:
            continue
        # Prefer medium-length readable texts
        readable = [int(i) for i in idxs if 25 <= len(texts[int(i)]) <= 320 and int(i) not in seen]
        pool = readable if len(readable) >= per_class else [int(i) for i in idxs if int(i) not in seen]
        if not pool:
            continue
        picks = rng.choice(pool, size=min(per_class, len(pool)), replace=False)
        for idx in picks:
            i = int(idx)
            chosen.append((i, ""))
            seen.add(i)
            if len(chosen) >= max_items:
                break
        if len(chosen) >= max_items:
            break

    out: list[tuple[str, int]] = []
    for i, tag in chosen:
        snippet = " ".join(texts[i].split())[:105]
        prefix = f"[{tag} | #{i} | True: {labels[y[i]]}] " if tag else f"[#{i} | True: {labels[y[i]]}] "
        out.append((prefix + snippet, i))
    return out


@cache
def _cached_test_probs(
    dataset: str,
    scheme: str,
    stem: str,
    arm: str,
    budget: str,
    zero_terms: tuple[str, ...] = (),
) -> np.ndarray:
    p = prep(dataset, scheme)
    if arm == "ens3":
        stems = ensemble_stems(dataset)
        return np.mean([_cached_test_probs(dataset, scheme, s, "written", budget, zero_terms) for s in stems], axis=0)
    if arm in ("tfidf_lr", "tfidf_nb"):
        clf = load_classic(dataset, scheme, arm, budget)
        if clf is None:
            return np.full((len(p.y_test), p.n_classes), 1.0 / p.n_classes, dtype=np.float64)
        proba = np.zeros((len(p.y_test), p.n_classes), dtype=np.float64)
        proba[:, clf.classes_] = clf.predict_proba(p.T_test)
        return proba
    if arm == "keyword_rules":
        rules, _ = load_keyword_rules(dataset)
        if rules is None:
            return np.full((len(p.y_test), p.n_classes), 1.0 / p.n_classes, dtype=np.float64)
        split = load_split(dataset, scheme)
        preds = kw_mod.predict(rules, split.test["text"].tolist())
        proba = np.zeros((len(p.y_test), p.n_classes), dtype=np.float64)
        proba[np.arange(len(preds)), preds] = 1.0
        return proba
    m = load_mlp_arm(dataset, scheme, stem, arm, budget, zero_terms)
    return predict_proba(m, p.X_test)


def pick_random_test_index(
    dataset: str,
    scheme: str,
    stem: str,
    budget: str,
    repair: str,
    custom_mute: str,
    class_filter: str = "Any class",
    mode: str = "any",
    exclude_idx: int | None = None,
) -> tuple[int, str, int, str]:
    """Pick a test item matching class_filter and mode ('any', 'win', 'error', 'borderline').

    Returns (idx, text, true_label, info_msg).
    """
    split = load_split(dataset, scheme)
    p = prep(dataset, scheme)
    labels = data.SPECS[dataset].label_names
    y = p.y_test
    n = len(y)

    mask = np.ones(n, dtype=bool)
    if class_filter and class_filter != "Any class" and class_filter in labels:
        mask &= (y == labels.index(class_filter))

    zterms = repair_terms(dataset, repair, custom_mute)
    if mode in ("win", "error", "borderline"):
        pw = _cached_test_probs(dataset, scheme, stem, "written", budget, zterms)
        pred_w = pw.argmax(1)
        if mode == "win":
            pr = _cached_test_probs(dataset, scheme, stem, "random", budget)
            pred_r = pr.argmax(1)
            cond = (pred_w == y) & (pred_r != y)
        elif mode == "error":
            cond = (pred_w != y)
        else:  # borderline
            top2 = np.partition(pw, -2, axis=1)[:, -2:]
            margin = top2[:, 1] - top2[:, 0]
            cond = margin < 0.25
        filtered = np.flatnonzero(mask & cond)
    else:
        filtered = np.flatnonzero(mask)

    note = ""
    if len(filtered) == 0:
        filtered = np.flatnonzero(mask)
        if len(filtered) == 0:
            filtered = np.arange(n)
        note = f"No exact match for filter `{mode}` ({class_filter}); picked from remaining pool."

    if exclude_idx is not None and len(filtered) > 1:
        filtered = filtered[filtered != exclude_idx]

    rng = np.random.default_rng()
    idx = int(rng.choice(filtered))
    return idx, split.test["text"].iloc[idx], int(y[idx]), note


def pick_disagreement_index(
    dataset: str,
    scheme: str,
    stem_a: str,
    arm_a: str,
    budget_a: str,
    repair_a: str,
    stem_b: str,
    arm_b: str,
    budget_b: str,
    repair_b: str,
    exclude_idx: int | None = None,
) -> tuple[int, str, int, str]:
    """Find a random test example where Model A and Model B predict different classes."""
    split = load_split(dataset, scheme)
    p = prep(dataset, scheme)
    pa = _cached_test_probs(dataset, scheme, stem_a, arm_a, budget_a, repair_terms(dataset, repair_a))
    pb = _cached_test_probs(dataset, scheme, stem_b, arm_b, budget_b, repair_terms(dataset, repair_b))
    diff = np.flatnonzero(pa.argmax(1) != pb.argmax(1))
    if len(diff) == 0:
        idx = int(np.random.default_rng().integers(0, len(p.y_test)))
        return idx, split.test["text"].iloc[idx], int(p.y_test[idx]), "Models agreed on the entire test set! Showing a random example."
    if exclude_idx is not None and len(diff) > 1:
        diff = diff[diff != exclude_idx]
    idx = int(np.random.default_rng().choice(diff))
    return idx, split.test["text"].iloc[idx], int(p.y_test[idx]), f"Found {len(diff)} disagreements on test set — picked #{idx}."


# ---------------------------------------------------------------------------
# Guided Auto-Demo Storyboard
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DemoStep:
    title: str
    narration: str
    dataset: str
    scheme: str
    stem: str
    budget: str
    repair: str
    perturb: str
    clone_mode: str
    extra_arm: str
    text_idx: int


@cache
def guided_story_steps() -> list[DemoStep]:
    """Curated ~10-step presentation tour covering every core finding of WarmDraft."""
    steps: list[DemoStep] = []
    url_idx, top6_idx = _vi_sms_flip_indices()
    vi_first = url_idx if url_idx is not None else 0
    vi_second = top6_idx if top6_idx is not None else min(1, len(load_split("vi_sms").test) - 1)

    steps.append(DemoStep(
        title="1 / 10  Zero-label VI SMS audit",
        narration="At 0 labels, opus_1 flags this legitimate carrier SMS as spam because <url> fires the suspicious_link unit.",
        dataset="vi_sms", scheme="official", stem="opus_1", budget="0",
        repair=REPAIR_MODES[0], perturb=PERTURB_MODES[0], clone_mode=CLONE_MODES[0],
        extra_arm="ens3", text_idx=vi_first,
    ))
    steps.append(DemoStep(
        title="2 / 10  Surgical W1 edit: zero <url>",
        narration="Zeroing the single <url> column in W1 immediately flips the prediction to ham with no retraining.",
        dataset="vi_sms", scheme="official", stem="opus_1", budget="0",
        repair=REPAIR_MODES[1], perturb=PERTURB_MODES[0], clone_mode=CLONE_MODES[0],
        extra_arm="ens3", text_idx=vi_first,
    ))
    steps.append(DemoStep(
        title="3 / 10  Carrier [TB] notice before pruning",
        narration="Unmodified opus_1 misclassifies this [TB] carrier notice as spam_or_scam at 0 human labels.",
        dataset="vi_sms", scheme="official", stem="opus_1", budget="0",
        repair=REPAIR_MODES[0], perturb=PERTURB_MODES[0], clone_mode=CLONE_MODES[0],
        extra_arm="ens3", text_idx=vi_second,
    ))
    steps.append(DemoStep(
        title="4 / 10  Surgical W1 edit: zero top-6 carrier terms",
        narration="Zeroing the 6 carrier shortcut terms in W1 flips the [TB] notice cleanly back to ham.",
        dataset="vi_sms", scheme="official", stem="opus_1", budget="0",
        repair=REPAIR_MODES[2], perturb=PERTURB_MODES[0], clone_mode=CLONE_MODES[0],
        extra_arm="ens3", text_idx=vi_second,
    ))
    if "neon_comp_1" in write_catalog("vi_sms"):
        steps.append(DemoStep(
            title="5 / 10  Compositional ReLU circuits (neon_comp_1)",
            narration="With inhibitory NOT/AND gates, neon_comp_1 classifies the same [TB] notice as ham without any pruning.",
            dataset="vi_sms", scheme="official", stem="neon_comp_1", budget="0",
            repair=REPAIR_MODES[0], perturb=PERTURB_MODES[0], clone_mode=CLONE_MODES[0],
            extra_arm="ens3", text_idx=vi_second,
        ))
    steps.append(DemoStep(
        title="6 / 10  Low-label fine-tuning (64 labels)",
        narration="Training on just 64 human labels shifts the written weights (see Δ below) and fixes the error.",
        dataset="vi_sms", scheme="official", stem="opus_1", budget="64",
        repair=REPAIR_MODES[0], perturb=PERTURB_MODES[0], clone_mode=CLONE_MODES[0],
        extra_arm="tfidf_lr", text_idx=vi_second,
    ))

    # Pick a clean Vietnamese complaint with accents for diacritic robustness
    vi_ocd_split = load_split("vi_ocd", "official")
    vi_ocd_idx = next(
        (i for i, (t, lab) in enumerate(zip(vi_ocd_split.test["text"], vi_ocd_split.test["label"]))
         if lab == 1 and 40 <= len(t) <= 220 and has_vi_diacritics(t)),
        0,
    )
    steps.append(DemoStep(
        title="7 / 10  Vietnamese robustness: stripped accents",
        narration="Removing diacritics causes accented vocabulary cues to miss on this Vietnamese product complaint.",
        dataset="vi_ocd", scheme="official", stem=default_stem("vi_ocd"), budget="0",
        repair=REPAIR_MODES[0], perturb="Strip Vietnamese diacritics", clone_mode=CLONE_MODES[0],
        extra_arm="ens3", text_idx=vi_ocd_idx,
    ))
    steps.append(DemoStep(
        title="8 / 10  Zero-cost bigram diacritic cloning",
        narration="Aliasing unaccented bigrams to accented W1 columns rescues the cues and restores confidence without retraining.",
        dataset="vi_ocd", scheme="official", stem=default_stem("vi_ocd"), budget="0",
        repair=REPAIR_MODES[0], perturb="Strip Vietnamese diacritics", clone_mode=CLONE_MODES[1],
        extra_arm="ens3", text_idx=vi_ocd_idx,
    ))

    # AG News 4-class win
    ag_idx, _, _, _ = pick_random_test_index("ag_news", "official", default_stem("ag_news"), "0", REPAIR_MODES[0], "", mode="win")
    steps.append(DemoStep(
        title="9 / 10  English 4-class news (0 labels)",
        narration="The same 16-unit written MLP classifies English news topics at 0 labels while Random and Shuffled miss.",
        dataset="ag_news", scheme="official", stem=default_stem("ag_news"), budget="0",
        repair=REPAIR_MODES[0], perturb=PERTURB_MODES[0], clone_mode=CLONE_MODES[0],
        extra_arm="keyword_rules", text_idx=ag_idx,
    ))

    # Banking77 77-class win
    b77_idx, _, _, _ = pick_random_test_index("banking77", "official", default_stem("banking77"), "0", REPAIR_MODES[0], "", mode="win")
    steps.append(DemoStep(
        title="10 / 10  Scaling to 77 banking intents (0 labels)",
        narration="Above 16 classes, WarmDraft uses one written unit per class and hits the exact intent at 0 human labels.",
        dataset="banking77", scheme="official", stem=default_stem("banking77"), budget="0",
        repair=REPAIR_MODES[0], perturb=PERTURB_MODES[0], clone_mode=CLONE_MODES[0],
        extra_arm="name_init", text_idx=b77_idx,
    ))
    return steps


# ---------------------------------------------------------------------------
# Tab 2: Side-by-Side Comparison & Budget/Arm Matrix
# ---------------------------------------------------------------------------

def compare_two_models(
    raw_text: str,
    dataset: str,
    scheme: str,
    stem_a: str, arm_a: str, budget_a: str, repair_a: str, clone_a: str,
    stem_b: str, arm_b: str, budget_b: str, repair_b: str, clone_b: str,
    perturb: str,
    true_label_idx: int | None = None,
) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame, Any, str]:
    if not raw_text or not raw_text.strip():
        return {}, {}, pd.DataFrame(), pd.DataFrame(), None, "Paste or pick a text to compare."

    text = transform_text(raw_text, perturb)
    labels = data.SPECS[dataset].label_names
    z_a = repair_terms(dataset, repair_a)
    z_b = repair_terms(dataset, repair_b)

    pa, note_a = predict_arm_single(text, dataset, scheme, stem_a, arm_a, budget_a, z_a, clone_a)
    pb, note_b = predict_arm_single(text, dataset, scheme, stem_b, arm_b, budget_b, z_b, clone_b)

    pred_a, pred_b = int(pa.argmax()), int(pb.argmax())

    def _fired_table(stem: str, arm: str, budget: str, zt: tuple[str, ...], cm: str, pred_c: int) -> pd.DataFrame:
        if arm not in ("written", "shuffled", "sign_only", "frozen_head", "name_init"):
            return pd.DataFrame([{"info": f"Fired hidden units view applies to named MLP arms (selected: {arm})."}])
        p = prep(dataset, scheme)
        m = load_mlp_arm(dataset, scheme, stem, arm, budget, zt)
        X, _ = featurise_texts([text], dataset, stem, cm) if arm == "written" else (featurise([text], p.vocab), [])
        x = torch.from_numpy(X.toarray())
        present = np.flatnonzero(x[0].numpy())
        with torch.no_grad():
            h = torch.relu(m.hidden(x))[0].numpy()
        W1 = m.hidden.weight.detach().numpy()
        W2 = m.out.weight.detach().numpy()
        names = list(labels) if arm == "name_init" else parsed_write(dataset, stem).unit_names
        rows = []
        for j in np.flatnonzero(h > 0):
            terms = sorted(present, key=lambda t: -abs(W1[j, t]))[:4]
            rows.append({
                "unit": names[j] if j < len(names) else f"unit {j}",
                "act": round(float(h[j]), 2),
                f"push→{labels[pred_c]}": round(float(W2[pred_c, j] * h[j]), 2),
                "top terms": ", ".join(f"{p.vocab.terms[t]} ({W1[j, t]:+.2f})" for t in terms if abs(W1[j, t]) > 0.05),
            })
        if not rows:
            return pd.DataFrame(columns=["unit", "act", f"push→{labels[pred_c]}", "top terms"])
        return pd.DataFrame(rows).sort_values(f"push→{labels[pred_c]}", ascending=False, key=abs).head(10)

    df_a = _fired_table(stem_a, arm_a, budget_a, z_a, clone_a, pred_a)
    df_b = _fired_table(stem_b, arm_b, budget_b, z_b, clone_b, pred_b)

    # Bar chart of top classes (up to 8 classes for readability)
    top_k = min(len(labels), 8)
    top_cls = np.argsort(-(pa + pb))[:top_k]
    fig = Figure(figsize=(7.2, 3.3), dpi=120)
    ax = fig.add_subplot(111)
    y_pos = np.arange(len(top_cls))
    h_bar = 0.36
    lbl_a = f"A: {arm_a} ({stem_a}, B={budget_a})"
    lbl_b = f"B: {arm_b} ({stem_b}, B={budget_b})"
    ax.barh(y_pos - h_bar / 2, pa[top_cls], height=h_bar, label=lbl_a, color="#2563eb", alpha=0.88)
    ax.barh(y_pos + h_bar / 2, pb[top_cls], height=h_bar, label=lbl_b, color="#f97316", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels[c] for c in top_cls], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Predicted Probability")
    ax.set_title("Model A vs Model B Class Probabilities")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()

    agree = "**AGREE**" if pred_a == pred_b else "**DISAGREE** ⚡"
    gt = f" · Ground truth: `{labels[true_label_idx]}`" if true_label_idx is not None else ""
    summary = (
        f"### {agree}{gt}\n"
        f"- **Model A** (`{arm_a}`, `{stem_a}`, B=`{budget_a}`): **`{labels[pred_a]}`** ({pa[pred_a]*100:.1f}%) — _{note_a}_\n"
        f"- **Model B** (`{arm_b}`, `{stem_b}`, B=`{budget_b}`): **`{labels[pred_b]}`** ({pb[pred_b]*100:.1f}%) — _{note_b}_"
    )
    to_dict = lambda arr: {lab: float(v) for lab, v in zip(labels, arr)}
    return to_dict(pa), to_dict(pb), df_a, df_b, fig, summary


def budget_arm_matrix(
    raw_text: str,
    dataset: str,
    scheme: str,
    stem: str,
    repair: str,
    perturb: str,
    clone_mode: str,
    true_label_idx: int | None = None,
) -> tuple[pd.DataFrame, Any]:
    """Sweep budgets (0, 8, 16, 64, 256) across key arms on a single text."""
    if not raw_text or not raw_text.strip():
        return pd.DataFrame(), None
    text = transform_text(raw_text, perturb)
    labels = data.SPECS[dataset].label_names
    zterms = repair_terms(dataset, repair)
    sweep_budgets = ["0", "8", "16", "64", "256"]
    sweep_arms = [
        ("Written", "written"),
        ("3-Fam Ensemble", "ens3"),
        ("Random", "random"),
        ("Shuffled", "shuffled"),
        ("Sign-Only", "sign_only"),
        ("TF-IDF LR", "tfidf_lr"),
        ("Multinomial NB", "tfidf_nb"),
    ]

    # Pick target class to plot: true label if known, else Written@0 predicted class
    p0, _ = predict_arm_single(text, dataset, scheme, stem, "written", "0", zterms, clone_mode)
    target_c = true_label_idx if true_label_idx is not None else int(p0.argmax())
    target_name = labels[target_c]

    rows = []
    curves: dict[str, list[float]] = {}
    for title, arm_key in sweep_arms:
        row: dict[str, Any] = {"Arm": title}
        ys = []
        for b in sweep_budgets:
            pr, _ = predict_arm_single(text, dataset, scheme, stem, arm_key, b, zterms, clone_mode)
            pred = int(pr.argmax())
            mark = ""
            if true_label_idx is not None:
                mark = " ✅" if pred == true_label_idx else " ❌"
            row[f"B={b}"] = f"{labels[pred]} ({pr[pred]*100:.0f}%){mark}"
            ys.append(float(pr[target_c]))
        rows.append(row)
        curves[title] = ys

    fig = Figure(figsize=(7.2, 3.4), dpi=120)
    ax = fig.add_subplot(111)
    xs = np.arange(len(sweep_budgets))
    palette = ["#2563eb", "#7c3aed", "#64748b", "#f59e0b", "#10b981", "#ec4899", "#06b6d4"]
    for (title, ys), col in zip(curves.items(), palette):
        lw = 2.6 if title in ("Written", "3-Fam Ensemble") else 1.5
        ls = "-" if title in ("Written", "3-Fam Ensemble", "TF-IDF LR") else "--"
        ax.plot(xs, ys, marker="o", linewidth=lw, linestyle=ls, label=title, color=col)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b} labels" for b in sweep_budgets])
    ax.set_ylim(-0.04, 1.06)
    ax.set_ylabel(f"P('{target_name}')")
    suffix = " (ground truth)" if true_label_idx is not None else " (Written@0 pred)"
    ax.set_title(f"Confidence on '{target_name}'{suffix} Across Label Budgets")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8, loc="best")
    fig.tight_layout()
    return pd.DataFrame(rows), fig


# ---------------------------------------------------------------------------
# Tab 3: Live Batch Eval & Test-Set Browser
# ---------------------------------------------------------------------------

def run_batch_eval(
    dataset: str,
    scheme: str,
    stem: str,
    budget: str,
    repair: str,
    custom_mute: str,
    sample_cap: str,
    row_filter: str,
) -> tuple[pd.DataFrame, Any, pd.DataFrame, str]:
    """Evaluate all arms live on the test set (or stratified slice) and return metrics + browsable rows."""
    p = prep(dataset, scheme)
    split = load_split(dataset, scheme)
    labels = data.SPECS[dataset].label_names
    zterms = repair_terms(dataset, repair, custom_mute)
    n_total = len(p.y_test)

    if sample_cap == "Full test set" or int(sample_cap) >= n_total:
        sel = np.arange(n_total)
    else:
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(n_total, size=int(sample_cap), replace=False))

    y_sub = p.y_test[sel]
    arms_to_eval = [
        ("LLM-Written (" + stem + ")", "written"),
        ("3-Family Ensemble", "ens3"),
        ("Random Init", "random"),
        ("Shuffled Control", "shuffled"),
        ("Sign-Only Control", "sign_only"),
        ("Class-Name Init", "name_init"),
        ("TF-IDF Logistic Reg.", "tfidf_lr"),
        ("Multinomial Naive Bayes", "tfidf_nb"),
        ("LLM Keyword Rules (0-lbl)", "keyword_rules"),
    ]

    metric_rows = []
    probs_cache: dict[str, np.ndarray] = {}
    for title, arm_key in arms_to_eval:
        if arm_key in ("tfidf_lr", "tfidf_nb") and budget == "0":
            continue
        pr_full = _cached_test_probs(dataset, scheme, stem, arm_key, budget, zterms if arm_key in ("written", "ens3") else ())
        pr_sub = pr_full[sel]
        probs_cache[arm_key] = pr_sub
        m = evaluate(y_sub, pr_sub)
        row = {
            "Model / Arm": title,
            "Macro-F1": round(m["macro_f1"], 4),
            "Accuracy": round(m["accuracy"], 4),
            "PR-AUC": round(m["pr_auc"], 4),
        }
        if "recall_at_5fpr" in m:
            row["Recall@5%FPR"] = round(m["recall_at_5fpr"], 4)
        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows).sort_values("Macro-F1", ascending=False).reset_index(drop=True)

    # Plot Macro-F1 bar chart
    fig = Figure(figsize=(7.6, 3.4), dpi=120)
    ax = fig.add_subplot(111)
    names = metrics_df["Model / Arm"].tolist()
    vals = metrics_df["Macro-F1"].tolist()
    colors = ["#2563eb" if "Written" in n or "Ensemble" in n else "#94a3b8" for n in names]
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, vals, color=colors, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, min(1.08, max(vals, default=0.5) + 0.14))
    ax.set_xlabel("Macro-F1")
    ax.set_title(f"{dataset} ({scheme}) · B={budget} labels · n={len(sel)}/{n_total} test examples")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    # Build browsable per-example table
    pw = probs_cache["written"]
    pr = probs_cache["random"]
    pred_w = pw.argmax(1)
    pred_r = pr.argmax(1)
    texts = split.test["text"].tolist()

    browse_rows = []
    for pos, idx in enumerate(sel):
        w_ok = int(pred_w[pos]) == int(y_sub[pos])
        r_ok = int(pred_r[pos]) == int(y_sub[pos])
        if w_ok and not r_ok:
            status = "🏆 Written Win"
        elif w_ok and r_ok:
            status = "✅ Both Right"
        elif not w_ok and r_ok:
            status = "⚠️ Random Win"
        else:
            status = "❌ Both Wrong"

        if row_filter == "Written Wins only" and status != "🏆 Written Win":
            continue
        if row_filter == "Written Errors only" and w_ok:
            continue
        if row_filter == "Disagreements only" and int(pred_w[pos]) == int(pred_r[pos]):
            continue

        browse_rows.append({
            "idx": int(idx),
            "status": status,
            "true": labels[int(y_sub[pos])],
            "written_pred": labels[int(pred_w[pos])],
            "written_conf": round(float(pw[pos, pred_w[pos]]), 3),
            "random_pred": labels[int(pred_r[pos])],
            "text": " ".join(texts[int(idx)].split())[:180],
        })
        if len(browse_rows) >= 250:
            break

    browse_df = pd.DataFrame(browse_rows) if browse_rows else pd.DataFrame(
        columns=["idx", "status", "true", "written_pred", "written_conf", "random_pred", "text"]
    )
    n_wins = int(((pred_w == y_sub) & (pred_r != y_sub)).sum())
    n_errs = int((pred_w != y_sub).sum())
    summary = (
        f"Evaluated **{len(sel)}** test examples on `{dataset}` (`{scheme}`, draft `{stem}`, B=`{budget}`). "
        f"Written beats Random on **{n_wins}** examples ({n_wins/len(sel)*100:.1f}%) and makes **{n_errs}** errors. "
        f"Click any row below to load it into the **Live Inspector**!"
    )
    return metrics_df, fig, browse_df, summary


# ---------------------------------------------------------------------------
# Tab 4: Unit & Weight Explorer ("Brain Scan")
# ---------------------------------------------------------------------------

def unit_overview(dataset: str, stem: str, budget: str, scheme: str = "official") -> tuple[pd.DataFrame, list[str]]:
    p = prep(dataset, scheme)
    w0 = parsed_write(dataset, stem)
    m = load_mlp_arm(dataset, scheme, stem, "written", budget)
    W1 = m.hidden.weight.detach().numpy()
    b1 = m.hidden.bias.detach().numpy()
    W2 = m.out.weight.detach().numpy()
    labels = data.SPECS[dataset].label_names

    rows = []
    unit_choices = []
    for j in range(w0.W1.shape[0]):
        uname = w0.unit_names[j] if j < len(w0.unit_names) else f"unit {j}"
        unit_choices.append(f"{j}: {uname}")
        pos_c = int(np.argmax(W2[:, j]))
        neg_c = int(np.argmin(W2[:, j]))
        n_pos = int((w0.W1[j] > 0).sum())
        n_neg = int((w0.W1[j] < 0).sum())
        top_t = np.argsort(-np.abs(W1[j]))[:5]
        rows.append({
            "id": j,
            "unit_name": uname,
            "bias b1": round(float(b1[j]), 2),
            "+terms": n_pos,
            "-terms": n_neg,
            "strongest +class": f"{labels[pos_c]} ({W2[pos_c, j]:+.2f})",
            "strongest -class": f"{labels[neg_c]} ({W2[neg_c, j]:+.2f})",
            "top weighted terms": ", ".join(f"{p.vocab.terms[t]} ({W1[j, t]:+.2f})" for t in top_t),
        })
    return pd.DataFrame(rows), unit_choices


def inspect_unit(dataset: str, stem: str, budget: str, unit_choice: str, scheme: str = "official") -> tuple[Any, pd.DataFrame, str]:
    if not unit_choice:
        return None, pd.DataFrame(), "Select a hidden unit to inspect."
    j = int(unit_choice.split(":", 1)[0])
    p = prep(dataset, scheme)
    w0 = parsed_write(dataset, stem)
    m = load_mlp_arm(dataset, scheme, stem, "written", budget)
    W1 = m.hidden.weight.detach().numpy()
    W1_init = w0.W1
    W2 = m.out.weight.detach().numpy()
    b1 = float(m.hidden.bias.detach().numpy()[j])
    labels = data.SPECS[dataset].label_names
    uname = w0.unit_names[j] if j < len(w0.unit_names) else f"unit {j}"

    # Top positive & top negative terms
    order_pos = np.argsort(-W1[j])[:12]
    order_neg = np.argsort(W1[j])[:8]
    sel = [int(t) for t in order_pos if W1[j, t] > 0.05] + [int(t) for t in order_neg if W1[j, t] < -0.05]
    sel = list(dict.fromkeys(sel))

    rows = [
        {
            "term": p.vocab.terms[t],
            "doc_freq": int(p.vocab.df[t]),
            "draft W1 (B=0)": round(float(W1_init[j, t]), 3),
            f"current W1 (B={budget})": round(float(W1[j, t]), 3),
            "Δ": round(float(W1[j, t] - W1_init[j, t]), 3),
        }
        for t in sel
    ]
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["term", "doc_freq", "draft W1 (B=0)", f"current W1 (B={budget})", "Δ"])

    fig = Figure(figsize=(7.4, 4.0), dpi=120)
    ax = fig.add_subplot(111)
    if sel:
        terms = [p.vocab.terms[t] for t in sel]
        vals = [float(W1[j, t]) for t in sel]
        cols = ["#10b981" if v >= 0 else "#ef4444" for v in vals]
        y_pos = np.arange(len(terms))
        ax.barh(y_pos, vals, color=cols, alpha=0.88)
        ax.axvline(0, color="#64748b", linewidth=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(terms, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("First-layer weight W1")
        ax.set_title(f"Unit #{j}: {uname} (bias b1 = {b1:+.2f}, B={budget})")
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    # Output weights summary
    out_order = np.argsort(-np.abs(W2[:, j]))[:6]
    out_str = ", ".join(f"`{labels[c]}`: **{W2[c, j]:+.2f}**" for c in out_order)
    info = f"**Unit `{uname}`** · bias $b_1$ = `{b1:+.2f}` · Output weights $W_2$: {out_str}"
    return fig, df, info


def search_vocab_term(dataset: str, stem: str, budget: str, query: str, scheme: str = "official") -> pd.DataFrame:
    if not query or not query.strip():
        return pd.DataFrame(columns=["term", "unit", "draft W1", "current W1", "Δ"])
    q = query.strip().lower()
    p = prep(dataset, scheme)
    w0 = parsed_write(dataset, stem)
    m = load_mlp_arm(dataset, scheme, stem, "written", budget)
    W1 = m.hidden.weight.detach().numpy()
    W1_init = w0.W1

    matched_cols = [i for i, t in enumerate(p.vocab.terms) if q in t][:25]
    rows = []
    for col in matched_cols:
        for j in range(W1.shape[0]):
            if abs(W1[j, col]) > 0.15 or abs(W1_init[j, col]) > 0.15:
                rows.append({
                    "term": p.vocab.terms[col],
                    "unit": w0.unit_names[j] if j < len(w0.unit_names) else f"unit {j}",
                    "draft W1": round(float(W1_init[j, col]), 3),
                    "current W1": round(float(W1[j, col]), 3),
                    "Δ": round(float(W1[j, col] - W1_init[j, col]), 3),
                })
    if not rows:
        return pd.DataFrame([{"term": q, "unit": "(no written weight > 0.15 matched)", "draft W1": 0.0, "current W1": 0.0, "Δ": 0.0}])
    return pd.DataFrame(rows).sort_values("current W1", ascending=False, key=abs).head(40)


# ---------------------------------------------------------------------------
# Tab 5: Saved Benchmark Curves from results/*.csv
# ---------------------------------------------------------------------------

@cache
def _load_saved_benchmarks() -> dict[str, pd.DataFrame]:
    loaded = {}
    for fname in ("main.csv", "main_ext.csv", "p5_neon_main.csv", "p5_comp.csv",
                  "baselines.csv", "p3_baselines_ext.csv", "keyword_rules.csv", "p5_ensemble.csv"):
        path = RESULTS_DIR / fname
        if path.exists():
            loaded[fname] = pd.read_csv(path)
    return loaded


def plot_saved_benchmark(dataset: str, metric: str = "macro_f1", scheme: str = "official") -> tuple[Any, pd.DataFrame, str]:
    """Plot committed multi-seed learning curves for `dataset` from results/*.csv."""
    dfs = _load_saved_benchmarks()
    budget_order = ["0", "8", "16", "64", "256", "all"]
    series: dict[str, dict[str, float]] = {}

    def _collect(df: pd.DataFrame | None, label_fn, filter_fn) -> None:
        if df is None or metric not in df.columns:
            return
        sub = df[df["dataset"] == dataset].copy()
        if "scheme" in sub.columns:
            sub = sub[sub["scheme"] == scheme]
        sub = sub[filter_fn(sub)]
        if sub.empty:
            return
        sub["budget"] = sub["budget"].astype(str)
        for name, grp in sub.groupby(label_fn(sub)):
            means = grp.groupby("budget")[metric].mean().to_dict()
            series.setdefault(name, {}).update(means)

    # Opus & Astra & Random & Shuffled from main.csv / main_ext.csv
    for key in ("main.csv", "main_ext.csv"):
        df = dfs.get(key)
        if df is None:
            continue
        sub = df[df["dataset"] == dataset]
        if sub.empty:
            continue
        if "scheme" in sub.columns:
            sub = sub[sub["scheme"] == scheme]
        if sub.empty:
            continue
        sub = sub.copy()
        sub["budget"] = sub["budget"].astype(str)

        def _arm_label(row) -> str:
            arm = str(row["arm"])
            w = str(row.get("write", ""))
            if arm == "written":
                if w.startswith("opus"):
                    return "Written (Opus)"
                if w.startswith("astra"):
                    return "Written (Astra)"
                return "Written"
            if arm == "random":
                return "Random Init"
            if arm == "shuffled":
                return "Shuffled Control"
            return ""

        sub["series"] = sub.apply(_arm_label, axis=1)
        sub = sub[sub["series"] != ""]
        for sname, grp in sub.groupby("series"):
            if metric in grp.columns:
                series[sname] = grp.groupby("budget")[metric].mean().to_dict()

    # Neon (Part 5)
    _collect(
        dfs.get("p5_neon_main.csv"),
        lambda s: pd.Series("Written (Neon)", index=s.index),
        lambda s: s["arm"] == "written",
    )
    # Neon-Comp (Part 5 T18)
    _collect(
        dfs.get("p5_comp.csv"),
        lambda s: pd.Series("Written (Neon-Comp)", index=s.index),
        lambda s: s["group"] == "neon_comp",
    )
    # 3-Family Ensemble (Part 5 T17b, official scheme only)
    if scheme == "official":
        _collect(
            dfs.get("p5_ensemble.csv"),
            lambda s: pd.Series("3-Family Ensemble", index=s.index),
            lambda s: s["group"] == "cross3",
        )
    # Classic TF-IDF LR baseline
    for key in ("baselines.csv", "p3_baselines_ext.csv"):
        df = dfs.get(key)
        if df is not None and metric in df.columns:
            sub = df[(df["dataset"] == dataset) & (df["model"] == "lr_tfidf")]
            if "scheme" in sub.columns:
                sub = sub[sub["scheme"] == scheme]
            if not sub.empty:
                sub = sub.copy()
                sub["budget"] = sub["budget"].astype(str)
                series["TF-IDF Logistic Reg."] = sub.groupby("budget")[metric].mean().to_dict()

    # Keyword rules horizontal reference (0-label only, official)
    kw_val = None
    if scheme == "official" and "keyword_rules.csv" in dfs and metric in dfs["keyword_rules.csv"].columns:
        kw_sub = dfs["keyword_rules.csv"][dfs["keyword_rules.csv"]["dataset"] == dataset]
        if not kw_sub.empty:
            kw_val = float(kw_sub[metric].mean())

    fig = Figure(figsize=(8.0, 4.1), dpi=120)
    ax = fig.add_subplot(111)
    style_map = {
        "3-Family Ensemble": ("#7c3aed", "-", 2.8, "D"),
        "Written (Neon-Comp)": ("#059669", "-", 2.5, "s"),
        "Written (Neon)": ("#10b981", "-", 2.3, "o"),
        "Written (Opus)": ("#2563eb", "-", 2.3, "o"),
        "Written (Astra)": ("#0ea5e9", "-", 2.0, "^"),
        "TF-IDF Logistic Reg.": ("#ec4899", "-.", 1.9, "v"),
        "Shuffled Control": ("#f59e0b", "--", 1.7, "x"),
        "Random Init": ("#64748b", ":", 1.9, "o"),
    }

    present_budgets = [b for b in budget_order if any(b in d for d in series.values())]
    x_map = {b: i for i, b in enumerate(present_budgets)}
    rows = []
    for sname in style_map:
        if sname not in series:
            continue
        d = series[sname]
        xs = [x_map[b] for b in present_budgets if b in d]
        ys = [d[b] for b in present_budgets if b in d]
        col, ls, lw, mk = style_map[sname]
        ax.plot(xs, ys, label=sname, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=6)
        row = {"Method": sname}
        for b in present_budgets:
            row[f"B={b}"] = round(d[b], 4) if b in d else None
        rows.append(row)

    if kw_val is not None:
        ax.axhline(kw_val, color="#ef4444", linestyle="--", linewidth=1.4, label=f"LLM Keyword Rules (0-lbl: {kw_val:.3f})")
        rows.append({"Method": "LLM Keyword Rules (0-lbl)", "B=0": round(kw_val, 4)})

    ax.set_xticks(range(len(present_budgets)))
    ax.set_xticklabels([f"{b} labels" if b != "all" else "All labels" for b in present_budgets])
    ax.set_ylabel(metric.replace("_", " ").upper())
    ax.set_title(f"Saved Multi-Seed Benchmark Curves — {dataset} ({scheme})")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    fig.tight_layout()

    table_df = pd.DataFrame(rows) if rows else pd.DataFrame()
    note = f"Showing committed multi-seed means from `results/` for **{DATASET_META.get(dataset, dataset)}** (`{scheme}` split)."
    return fig, table_df, note


# ---------------------------------------------------------------------------
# Structured JSON API Payloads for the FastAPI Web Frontend
# ---------------------------------------------------------------------------

def _top_probs_list(labels: tuple[str, ...], probs: np.ndarray, top_k: int = 6) -> list[dict[str, Any]]:
    order = np.argsort(-probs)[: min(len(labels), top_k)]
    return [{"label": labels[int(c)], "idx": int(c), "prob": round(float(probs[int(c)]), 5)} for c in order]


def api_metadata() -> dict[str, Any]:
    datasets = []
    for ds in data.EVAL_DATASETS:
        spec = data.SPECS[ds]
        stems = write_stems(ds)
        grouped = {
            "Opus": [s for s in stems if s.startswith("opus_")],
            "Astra": [s for s in stems if s.startswith("astra_")],
            "Gemini 4 Neon": [s for s in stems if s.startswith("neon_") and not s.startswith("neon_comp_")],
            "Neon-Comp (ReLU circuits)": [s for s in stems if s.startswith("neon_comp_")],
        }
        datasets.append({
            "id": ds,
            "label": DATASET_META.get(ds, ds),
            "language": spec.language,
            "is_vi": ds in VI_DATASETS,
            "n_classes": len(spec.label_names),
            "classes": list(spec.label_names),
            "schemes": schemes_for(ds),
            "stems": stems,
            "stem_groups": {k: v for k, v in grouped.items() if v},
            "default_stem": default_stem(ds),
        })
    return {
        "datasets": datasets,
        "budgets": BUDGET_CHOICES,
        "extra_arms": [{"label": lbl, "id": aid} for lbl, aid in EXTRA_ARMS],
        "repair_modes": REPAIR_MODES,
        "perturb_modes": PERTURB_MODES,
        "clone_modes": CLONE_MODES,
        "guided_steps": [
            {"index": i, "title": st.title, "dataset": st.dataset}
            for i, st in enumerate(guided_story_steps())
        ],
    }


def api_curated_list(dataset: str, scheme: str = "official") -> list[dict[str, Any]]:
    split = load_split(dataset, scheme)
    labels = data.SPECS[dataset].label_names
    choices = curated_list_choices(dataset, scheme, max_items=36)
    out = []
    for display, idx in choices:
        gt = int(split.test["label"].iloc[idx])
        raw = split.test["text"].iloc[idx]
        snippet = " ".join(raw.split())[:92]
        tag = ""
        if "URL-flip" in display:
            tag = "URL flip"
        elif "Top-6-flip" in display:
            tag = "Top-6 flip"
        out.append({
            "idx": int(idx),
            "true_idx": gt,
            "true_label": labels[gt],
            "tag": tag,
            "snippet": snippet,
            "text": raw,
        })
    return out


def api_inspect(
    raw_text: str,
    dataset: str,
    scheme: str = "official",
    stem: str | None = None,
    budget: str = "0",
    repair: str = REPAIR_MODES[0],
    custom_mute: str = "",
    perturb: str = PERTURB_MODES[0],
    clone_mode: str = CLONE_MODES[0],
    extra_arm: str = "ens3",
    true_label_idx: int | None = None,
) -> dict[str, Any]:
    stem = stem or default_stem(dataset)
    labels = data.SPECS[dataset].label_names
    p = prep(dataset, scheme)
    if not raw_text or not raw_text.strip():
        return {"empty": True, "vocab_size": len(p.vocab), "matched_count": 0}

    text = transform_text(raw_text, perturb)
    w0 = parsed_write(dataset, stem)
    zterms = repair_terms(dataset, repair, custom_mute)
    zset = set(zterms)

    m_w = load_mlp_arm(dataset, scheme, stem, "written", budget, zterms)
    m_r = load_mlp_arm(dataset, scheme, stem, "random", budget)
    m_s = load_mlp_arm(dataset, scheme, stem, "shuffled", budget)

    X_w, cloned_hits = featurise_texts([text], dataset, stem, clone_mode)
    X_std = featurise([text], p.vocab)
    x_w = torch.from_numpy(X_w.toarray())
    x_std = torch.from_numpy(X_std.toarray())

    pw = _mlp_probs_single(m_w, x_w)
    pr = _mlp_probs_single(m_r, x_std)
    ps = _mlp_probs_single(m_s, x_std)
    pe, extra_note = predict_arm_single(text, dataset, scheme, stem, extra_arm, budget, zterms, clone_mode)

    pred_w, pred_r, pred_s, pred_e = int(pw.argmax()), int(pr.argmax()), int(ps.argmax()), int(pe.argmax())
    present = np.flatnonzero(x_w[0].numpy())

    with torch.no_grad():
        pre = m_w.hidden(x_w)[0].numpy()
        h = np.maximum(pre, 0.0)
    W1 = m_w.hidden.weight.detach().numpy()
    W2 = m_w.out.weight.detach().numpy()
    W1_init = w0.W1

    # Effective per-term push through active ReLU units (plus show muted terms with their original draft weight)
    active_mask = (pre > 0).astype(np.float32)
    eff = (W2[pred_w] * active_mask) @ W1
    eff_init = (w0.W2[pred_w] * (np.maximum(w0.W1 @ x_w[0].numpy() + w0.b1, 0.0) > 0)) @ w0.W1

    tokens_out = []
    for t in present:
        term = p.vocab.terms[int(t)]
        val = float(eff[int(t)])
        muted = term in zset
        sort_score = abs(float(eff_init[int(t)])) if muted else abs(val)
        tokens_out.append({
            "term": term,
            "push": round(val, 3),
            "draft_push": round(float(eff_init[int(t)]), 3),
            "muted": muted,
            "_sort": sort_score,
        })
    tokens_out.sort(key=lambda d: (-1 if d["muted"] else 0, -d["_sort"]))
    tokens_out = [{k: v for k, v in d.items() if k != "_sort"} for d in tokens_out[:28]]

    # Fired units (filter out <0.05 random-noise activations with no matched written terms)
    units_out = []
    for j in np.flatnonzero(h > 0):
        j_i = int(j)
        top_t = sorted(present, key=lambda t: -abs(W1[j_i, int(t)]))[:6]
        t_list = [
            {
                "term": p.vocab.terms[int(t)],
                "w": round(float(W1[j_i, int(t)]), 2),
                "delta": round(float(W1[j_i, int(t)] - W1_init[j_i, int(t)]), 2),
            }
            for t in top_t if abs(W1[j_i, int(t)]) > 0.05 or abs(W1_init[j_i, int(t)]) > 0.05
        ]
        act_v = float(h[j_i])
        push_v = float(W2[pred_w, j_i] * h[j_i])
        if not t_list and act_v < 0.05 and abs(push_v) < 0.05:
            continue
        units_out.append({
            "id": j_i,
            "name": w0.unit_names[j_i] if j_i < len(w0.unit_names) else f"unit_{j_i}",
            "activation": round(act_v, 3),
            "push": round(push_v, 3),
            "terms": t_list,
        })
    units_out.sort(key=lambda u: -abs(u["push"]))

    # Weight shifts
    shifts_out = []
    for t in present:
        t_i = int(t)
        j_best = int(np.argmax(np.abs(W1[:, t_i] - W1_init[:, t_i]) + 0.01 * np.abs(W1_init[:, t_i])))
        if abs(W1_init[j_best, t_i]) > 0.05 or abs(W1[j_best, t_i] - W1_init[j_best, t_i]) > 0.02:
            shifts_out.append({
                "term": p.vocab.terms[t_i],
                "unit": w0.unit_names[j_best] if j_best < len(w0.unit_names) else f"unit_{j_best}",
                "draft_w": round(float(W1_init[j_best, t_i]), 3),
                "curr_w": round(float(W1[j_best, t_i]), 3),
                "delta": round(float(W1[j_best, t_i] - W1_init[j_best, t_i]), 3),
            })
    shifts_out.sort(key=lambda s: -abs(s["delta"]))

    def _arm_block(title: str, arr: np.ndarray, pred_i: int, sub: str) -> dict[str, Any]:
        return {
            "title": title,
            "subtitle": sub,
            "pred_idx": pred_i,
            "pred_label": labels[pred_i],
            "conf": round(float(arr[pred_i]), 5),
            "correct": None if true_label_idx is None else (pred_i == true_label_idx),
            "top": _top_probs_list(labels, arr, top_k=5),
        }

    return {
        "empty": False,
        "dataset": dataset,
        "scheme": scheme,
        "stem": stem,
        "budget": budget,
        "matched_count": int(len(present)),
        "vocab_size": len(p.vocab),
        "true_label_idx": true_label_idx,
        "true_label": labels[true_label_idx] if true_label_idx is not None else None,
        "transformed_text": text if perturb != PERTURB_MODES[0] else "",
        "cloned_hits": [{"from": a, "to": b} for a, b in cloned_hits[:12]],
        "muted_terms": list(zterms),
        "pred_label": labels[pred_w],
        "arms": [
            _arm_block("LLM-Written", pw, pred_w, f"{stem} · {budget} labels"),
            _arm_block("Random Init", pr, pred_r, f"seed 0 · {budget} labels"),
            _arm_block("Shuffled Control", ps, pred_s, f"freq-binned · {budget} labels"),
            _arm_block(EXTRA_ARM_LABELS.get(extra_arm, extra_arm), pe, pred_e, extra_note),
        ],
        "tokens": tokens_out,
        "units": units_out,
        "shifts": shifts_out[:12],
    }


def api_guided_step(step_idx: int) -> dict[str, Any]:
    steps = guided_story_steps()
    idx = int(step_idx) % len(steps)
    st = steps[idx]
    sp = load_split(st.dataset, st.scheme)
    txt = sp.test["text"].iloc[st.text_idx]
    gt = int(sp.test["label"].iloc[st.text_idx])
    inspection = api_inspect(
        txt, st.dataset, st.scheme, st.stem, st.budget, st.repair, "",
        st.perturb, st.clone_mode, st.extra_arm, gt,
    )
    return {
        "step_idx": idx,
        "total_steps": len(steps),
        "title": st.title,
        "narration": st.narration.replace("**", ""),
        "state": {
            "dataset": st.dataset,
            "scheme": st.scheme,
            "stem": st.stem,
            "budget": st.budget,
            "repair": st.repair,
            "custom_mute": "",
            "perturb": st.perturb,
            "clone_mode": st.clone_mode,
            "extra_arm": st.extra_arm,
            "text_idx": st.text_idx,
            "text": txt,
            "true_label_idx": gt,
        },
        "inspection": inspection,
    }


def api_compare(
    raw_text: str,
    dataset: str,
    scheme: str,
    stem_a: str, arm_a: str, budget_a: str, repair_a: str, clone_a: str,
    stem_b: str, arm_b: str, budget_b: str, repair_b: str, clone_b: str,
    perturb: str = PERTURB_MODES[0],
    true_label_idx: int | None = None,
) -> dict[str, Any]:
    if not raw_text or not raw_text.strip():
        return {"empty": True}
    text = transform_text(raw_text, perturb)
    labels = data.SPECS[dataset].label_names
    z_a = repair_terms(dataset, repair_a)
    z_b = repair_terms(dataset, repair_b)
    pa, note_a = predict_arm_single(text, dataset, scheme, stem_a, arm_a, budget_a, z_a, clone_a)
    pb, note_b = predict_arm_single(text, dataset, scheme, stem_b, arm_b, budget_b, z_b, clone_b)
    pred_a, pred_b = int(pa.argmax()), int(pb.argmax())

    def _units(stem: str, arm: str, budget: str, zt: tuple[str, ...], cm: str, pred_c: int) -> list[dict[str, Any]]:
        if arm not in ("written", "shuffled", "sign_only", "frozen_head", "name_init"):
            return []
        p = prep(dataset, scheme)
        m = load_mlp_arm(dataset, scheme, stem, arm, budget, zt)
        X, _ = featurise_texts([text], dataset, stem, cm) if arm == "written" else (featurise([text], p.vocab), [])
        x = torch.from_numpy(X.toarray())
        present = np.flatnonzero(x[0].numpy())
        with torch.no_grad():
            h = torch.relu(m.hidden(x))[0].numpy()
        W1 = m.hidden.weight.detach().numpy()
        W2 = m.out.weight.detach().numpy()
        names = list(labels) if arm == "name_init" else parsed_write(dataset, stem).unit_names
        rows = []
        for j in np.flatnonzero(h > 0):
            j_i = int(j)
            terms = sorted(present, key=lambda t: -abs(W1[j_i, int(t)]))[:4]
            rows.append({
                "name": names[j_i] if j_i < len(names) else f"unit_{j_i}",
                "activation": round(float(h[j_i]), 2),
                "push": round(float(W2[pred_c, j_i] * h[j_i]), 2),
                "terms": ", ".join(f"{p.vocab.terms[int(t)]} ({W1[j_i, int(t)]:+.2f})" for t in terms if abs(W1[j_i, int(t)]) > 0.05),
            })
        rows.sort(key=lambda r: -abs(r["push"]))
        return rows[:10]

    top_k = min(len(labels), 8)
    top_cls = np.argsort(-(pa + pb))[:top_k]
    chart = [
        {"label": labels[int(c)], "prob_a": round(float(pa[int(c)]), 5), "prob_b": round(float(pb[int(c)]), 5)}
        for c in top_cls
    ]
    return {
        "empty": False,
        "agree": pred_a == pred_b,
        "true_label": labels[true_label_idx] if true_label_idx is not None else None,
        "model_a": {
            "pred_label": labels[pred_a], "conf": round(float(pa[pred_a]), 5), "note": note_a,
            "correct": None if true_label_idx is None else (pred_a == true_label_idx),
            "top": _top_probs_list(labels, pa, 5),
            "units": _units(stem_a, arm_a, budget_a, z_a, clone_a, pred_a),
        },
        "model_b": {
            "pred_label": labels[pred_b], "conf": round(float(pb[pred_b]), 5), "note": note_b,
            "correct": None if true_label_idx is None else (pred_b == true_label_idx),
            "top": _top_probs_list(labels, pb, 5),
            "units": _units(stem_b, arm_b, budget_b, z_b, clone_b, pred_b),
        },
        "chart": chart,
    }


def api_sweep(
    raw_text: str,
    dataset: str,
    scheme: str,
    stem: str,
    repair: str,
    perturb: str,
    clone_mode: str,
    true_label_idx: int | None = None,
) -> dict[str, Any]:
    if not raw_text or not raw_text.strip():
        return {"empty": True}
    text = transform_text(raw_text, perturb)
    labels = data.SPECS[dataset].label_names
    zterms = repair_terms(dataset, repair)
    sweep_budgets = ["0", "8", "16", "64", "256"]
    sweep_arms = [
        ("Written", "written"),
        ("3-Family Ensemble", "ens3"),
        ("Random Init", "random"),
        ("Shuffled Control", "shuffled"),
        ("Sign-Only", "sign_only"),
        ("TF-IDF LR", "tfidf_lr"),
        ("Multinomial NB", "tfidf_nb"),
    ]
    p0, _ = predict_arm_single(text, dataset, scheme, stem, "written", "0", zterms, clone_mode)
    target_c = true_label_idx if true_label_idx is not None else int(p0.argmax())
    arms_out = []
    for title, arm_key in sweep_arms:
        cells = []
        curve = []
        for b in sweep_budgets:
            pr, _ = predict_arm_single(text, dataset, scheme, stem, arm_key, b, zterms, clone_mode)
            pred = int(pr.argmax())
            cells.append({
                "budget": b,
                "pred": labels[pred],
                "conf": round(float(pr[pred]), 4),
                "correct": None if true_label_idx is None else (pred == true_label_idx),
            })
            curve.append(round(float(pr[target_c]), 4))
        arms_out.append({"name": title, "cells": cells, "curve": curve})
    return {
        "empty": False,
        "target_label": labels[target_c],
        "is_ground_truth": true_label_idx is not None,
        "budgets": sweep_budgets,
        "arms": arms_out,
    }


def api_batch(
    dataset: str,
    scheme: str,
    stem: str,
    budget: str,
    repair: str,
    sample_cap: str = "300",
    row_filter: str = "Written Wins only",
) -> dict[str, Any]:
    p = prep(dataset, scheme)
    split = load_split(dataset, scheme)
    labels = data.SPECS[dataset].label_names
    zterms = repair_terms(dataset, repair)
    n_total = len(p.y_test)
    if sample_cap == "Full test set" or int(sample_cap) >= n_total:
        sel = np.arange(n_total)
    else:
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(n_total, size=int(sample_cap), replace=False))

    y_sub = p.y_test[sel]
    arms_to_eval = [
        (f"LLM-Written ({stem})", "written", True),
        ("3-Family Ensemble", "ens3", True),
        ("Random Init", "random", False),
        ("Shuffled Control", "shuffled", False),
        ("Sign-Only Control", "sign_only", False),
        ("Class-Name Init", "name_init", False),
        ("TF-IDF Logistic Reg.", "tfidf_lr", False),
        ("Multinomial Naive Bayes", "tfidf_nb", False),
        ("LLM Keyword Rules (0-lbl)", "keyword_rules", False),
    ]
    metrics = []
    probs_cache: dict[str, np.ndarray] = {}
    for title, arm_key, highlight in arms_to_eval:
        if arm_key in ("tfidf_lr", "tfidf_nb") and budget == "0":
            continue
        pr_full = _cached_test_probs(dataset, scheme, stem, arm_key, budget, zterms if arm_key in ("written", "ens3") else ())
        pr_sub = pr_full[sel]
        probs_cache[arm_key] = pr_sub
        m = evaluate(y_sub, pr_sub)
        metrics.append({
            "name": title,
            "arm": arm_key,
            "highlight": highlight,
            "macro_f1": round(m["macro_f1"], 4),
            "accuracy": round(m["accuracy"], 4),
            "pr_auc": round(m["pr_auc"], 4),
            "recall_at_5fpr": round(m["recall_at_5fpr"], 4) if "recall_at_5fpr" in m else None,
        })
    metrics.sort(key=lambda r: -r["macro_f1"])

    pw, pr = probs_cache["written"], probs_cache["random"]
    pred_w, pred_r = pw.argmax(1), pr.argmax(1)
    texts = split.test["text"].tolist()

    rows = []
    for pos, idx in enumerate(sel):
        w_ok = int(pred_w[pos]) == int(y_sub[pos])
        r_ok = int(pred_r[pos]) == int(y_sub[pos])
        if w_ok and not r_ok:
            status = "win"
        elif w_ok and r_ok:
            status = "both_right"
        elif not w_ok and r_ok:
            status = "random_win"
        else:
            status = "both_wrong"

        if row_filter == "Written Wins only" and status != "win":
            continue
        if row_filter == "Written Errors only" and w_ok:
            continue
        if row_filter == "Disagreements only" and int(pred_w[pos]) == int(pred_r[pos]):
            continue
        rows.append({
            "idx": int(idx),
            "status": status,
            "true_idx": int(y_sub[pos]),
            "true_label": labels[int(y_sub[pos])],
            "written_pred": labels[int(pred_w[pos])],
            "written_conf": round(float(pw[pos, pred_w[pos]]), 3),
            "random_pred": labels[int(pred_r[pos])],
            "snippet": " ".join(texts[int(idx)].split())[:160],
            "text": texts[int(idx)],
        })
        if len(rows) >= 250:
            break

    return {
        "n_eval": int(len(sel)),
        "n_total": int(n_total),
        "n_wins": int(((pred_w == y_sub) & (pred_r != y_sub)).sum()),
        "n_errors": int((pred_w != y_sub).sum()),
        "metrics": metrics,
        "rows": rows,
    }


def api_units(dataset: str, stem: str, budget: str = "0", unit_id: int = 0, scheme: str = "official") -> dict[str, Any]:
    p = prep(dataset, scheme)
    w0 = parsed_write(dataset, stem)
    m = load_mlp_arm(dataset, scheme, stem, "written", budget)
    W1 = m.hidden.weight.detach().numpy()
    W1_init = w0.W1
    b1 = m.hidden.bias.detach().numpy()
    W2 = m.out.weight.detach().numpy()
    labels = data.SPECS[dataset].label_names

    units = []
    for j in range(w0.W1.shape[0]):
        uname = w0.unit_names[j] if j < len(w0.unit_names) else f"unit_{j}"
        pos_c = int(np.argmax(W2[:, j]))
        neg_c = int(np.argmin(W2[:, j]))
        units.append({
            "id": j,
            "name": uname,
            "bias": round(float(b1[j]), 2),
            "n_pos": int((w0.W1[j] > 0).sum()),
            "n_neg": int((w0.W1[j] < 0).sum()),
            "pos_class": labels[pos_c],
            "pos_w": round(float(W2[pos_c, j]), 2),
            "neg_class": labels[neg_c],
            "neg_w": round(float(W2[neg_c, j]), 2),
        })

    sel_j = max(0, min(int(unit_id), w0.W1.shape[0] - 1))
    order_pos = np.argsort(-W1[sel_j])[:12]
    order_neg = np.argsort(W1[sel_j])[:8]
    term_ids = list(dict.fromkeys(
        [int(t) for t in order_pos if W1[sel_j, int(t)] > 0.05]
        + [int(t) for t in order_neg if W1[sel_j, int(t)] < -0.05]
    ))
    terms = [
        {
            "term": p.vocab.terms[t],
            "df": int(p.vocab.df[t]),
            "draft_w": round(float(W1_init[sel_j, t]), 3),
            "curr_w": round(float(W1[sel_j, t]), 3),
            "delta": round(float(W1[sel_j, t] - W1_init[sel_j, t]), 3),
        }
        for t in term_ids
    ]
    out_order = np.argsort(-np.abs(W2[:, sel_j]))[:8]
    out_weights = [{"label": labels[int(c)], "weight": round(float(W2[int(c), sel_j]), 3)} for c in out_order]

    return {
        "units": units,
        "selected": {
            "id": sel_j,
            "name": units[sel_j]["name"],
            "bias": units[sel_j]["bias"],
            "out_weights": out_weights,
            "terms": terms,
        },
    }


def api_search_term(dataset: str, stem: str, budget: str, query: str, scheme: str = "official") -> list[dict[str, Any]]:
    df = search_vocab_term(dataset, stem, budget, query, scheme)
    return [
        {
            "term": str(r["term"]),
            "unit": str(r["unit"]),
            "draft_w": float(r["draft W1"]),
            "curr_w": float(r["current W1"]),
            "delta": float(r["Δ"]),
        }
        for _, r in df.iterrows()
    ]


def api_benchmarks(dataset: str, metric: str = "macro_f1", scheme: str = "official") -> dict[str, Any]:
    dfs = _load_saved_benchmarks()
    budget_order = ["0", "8", "16", "64", "256", "all"]
    series: dict[str, dict[str, float]] = {}

    for key in ("main.csv", "main_ext.csv"):
        df = dfs.get(key)
        if df is None or metric not in df.columns:
            continue
        sub = df[df["dataset"] == dataset]
        if "scheme" in sub.columns:
            sub = sub[sub["scheme"] == scheme]
        if sub.empty:
            continue
        sub = sub.copy()
        sub["budget"] = sub["budget"].astype(str)

        def _arm_label(row) -> str:
            arm = str(row["arm"])
            w = str(row.get("write", ""))
            if arm == "written":
                if w.startswith("opus"):
                    return "Written (Opus)"
                if w.startswith("astra"):
                    return "Written (Astra)"
                return "Written"
            if arm == "random":
                return "Random Init"
            if arm == "shuffled":
                return "Shuffled Control"
            return ""

        sub["series"] = sub.apply(_arm_label, axis=1)
        sub = sub[sub["series"] != ""]
        for sname, grp in sub.groupby("series"):
            series[sname] = {k: round(float(v), 4) for k, v in grp.groupby("budget")[metric].mean().to_dict().items()}

    def _add_single(fname: str, label: str, pred_fn) -> None:
        df = dfs.get(fname)
        if df is None or metric not in df.columns:
            return
        sub = df[df["dataset"] == dataset]
        if "scheme" in sub.columns:
            sub = sub[sub["scheme"] == scheme]
        sub = sub[pred_fn(sub)]
        if sub.empty:
            return
        sub = sub.copy()
        sub["budget"] = sub["budget"].astype(str)
        series[label] = {k: round(float(v), 4) for k, v in sub.groupby("budget")[metric].mean().to_dict().items()}

    _add_single("p5_neon_main.csv", "Written (Neon)", lambda s: s["arm"] == "written")
    _add_single("p5_comp.csv", "Written (Neon-Comp)", lambda s: s["group"] == "neon_comp")
    if scheme == "official":
        _add_single("p5_ensemble.csv", "3-Family Ensemble", lambda s: s["group"] == "cross3")
    for key in ("baselines.csv", "p3_baselines_ext.csv"):
        _add_single(key, "TF-IDF Logistic Reg.", lambda s: s["model"] == "lr_tfidf")

    kw_val = None
    if scheme == "official" and "keyword_rules.csv" in dfs and metric in dfs["keyword_rules.csv"].columns:
        kw_sub = dfs["keyword_rules.csv"][dfs["keyword_rules.csv"]["dataset"] == dataset]
        if not kw_sub.empty:
            kw_val = round(float(kw_sub[metric].mean()), 4)

    present_budgets = [b for b in budget_order if any(b in d for d in series.values())]
    order = [
        ("3-Family Ensemble", "#6D28D9", "solid"),
        ("Written (Neon-Comp)", "#047857", "solid"),
        ("Written (Neon)", "#10B981", "solid"),
        ("Written (Opus)", "#1D4ED8", "solid"),
        ("Written (Astra)", "#0284C7", "solid"),
        ("TF-IDF Logistic Reg.", "#BE185D", "dashdot"),
        ("Shuffled Control", "#B45309", "dashed"),
        ("Random Init", "#64748B", "dotted"),
    ]
    out_series = [
        {"name": name, "color": col, "style": st, "points": series[name]}
        for name, col, st in order if name in series
    ]
    return {
        "dataset": dataset,
        "dataset_label": DATASET_META.get(dataset, dataset),
        "scheme": scheme,
        "metric": metric,
        "budgets": present_budgets,
        "series": out_series,
        "keyword_rules_val": kw_val,
    }

