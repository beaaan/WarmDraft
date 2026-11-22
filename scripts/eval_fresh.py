"""Turnkey evaluator for prospective / post-cutoff RQ4 datasets (Fresh VI SMS & Fresh News).

Implements the exact schema in `docs/annotation_guideline.md` for `data/fresh/fresh_sms.csv`:
  Columns: msg_id, received_date, sender_type, text, label_a, label_b, label [, note]

Also supports any generic post-cutoff CSV (e.g. `data/fresh/fresh_news.csv`) via `--dataset ag_news`
with columns `text, label` (plus optional `label_a, label_b`).

Checks & outputs:
  1. Inter-annotator agreement: Cohen's kappa, raw agreement %, disagreement count (when label_a/b exist).
  2. Date & leakage audit: verifies zero exact normalised-text overlap with training data.
  3. Evaluates existing models trained strictly on the public training split (`official`):
       - W@0, W@16, W@64, W@256, W@all (averaged over accepted writes and seeds 0..4)
       - Random MLP @ 16, 64, 256, all
       - TF-IDF + LR (C=1.0) & NB @ 16, 64, 256, all
       - T13 LLM keyword rules (K)
       - Optional `--with-bert` (PhoBERT / DistilBERT E@64, D@0, D@64 on GPU)
  4. Saves results/fresh_<dataset>.csv and reports/fresh_<dataset>.md.

Usage:
  uv run python scripts/eval_fresh.py data/fresh/fresh_sms.csv --dataset vi_sms
  uv run python scripts/eval_fresh.py data/fresh/fresh_news.csv --dataset ag_news --with-bert
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.naive_bayes import MultinomialNB

from experiment import write_files
from warmdraft import data, keywords, runner, writer
from warmdraft.features import MIN_DF, featurise
from warmdraft.metrics import evaluate
from warmdraft.model import predict_proba, random_init, train
from warmdraft.text import ngrams, normalise


def main() -> None:
    runner.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path, help="Path to frozen fresh CSV")
    ap.add_argument("--dataset", default="vi_sms", choices=data.EVAL_DATASETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--with-bert", action="store_true", help="Also train & evaluate E@64, D@0, D@64 on GPU")
    ap.add_argument("--out-stem", default=None, help="Output filename stem (default: fresh_<dataset>)")
    ap.add_argument("--out-dir", type=Path, default=data.ROOT)
    a = ap.parse_args()

    df = pd.read_csv(a.csv, keep_default_na=False, encoding="utf-8-sig")
    if "text" not in df.columns or "label" not in df.columns:
        raise SystemExit("CSV must contain at least `text` and `label` columns.")

    spec = data.SPECS[a.dataset]
    split = data.load(a.dataset, "official")
    prep = runner.prepare(a.dataset, "official")
    texts = df["text"].astype(str).tolist()
    y_fresh = df["label"].astype(int).to_numpy()

    # 1. Annotation agreement & metadata audit
    audit_lines = [
        f"# Fresh prospective evaluation: `{a.dataset}` (`{a.csv.name}`)",
        "",
        f"- **Rows:** {len(df)} | **Class counts:** "
        + ", ".join(f"{spec.label_names[c]}={int((y_fresh == c).sum())}" for c in range(prep.n_classes)),
    ]
    if "received_date" in df.columns:
        dates = sorted(d for d in df["received_date"].astype(str) if d.strip())
        if dates:
            audit_lines.append(f"- **Date range:** {dates[0]} .. {dates[-1]}")
    if "sender_type" in df.columns:
        vc = df["sender_type"].value_counts().to_dict()
        audit_lines.append("- **Sender types:** " + ", ".join(f"{k}={v}" for k, v in vc.items()))
    if {"label_a", "label_b"}.issubset(df.columns):
        la = df["label_a"].astype(int).to_numpy()
        lb = df["label_b"].astype(int).to_numpy()
        kappa = float(cohen_kappa_score(la, lb))
        agree = float((la == lb).mean())
        n_dis = int((la != lb).sum())
        audit_lines.append(
            f"- **Inter-annotator agreement:** Cohen's κ = **{kappa:.3f}**, raw agreement = **{agree:.1%}** ({n_dis} disagreements)"
        )

    # 2. Exact train-leakage check
    tr_norm = {normalise(t) for t in split.train["text"].tolist()}
    fr_norm = [normalise(t) for t in texts]
    n_overlap = sum(t in tr_norm for t in fr_norm)
    audit_lines.append(
        f"- **Exact normalised overlap with public train:** {n_overlap} / {len(df)} ({n_overlap / max(1, len(df)):.1%})"
    )

    # 3. Featurise fresh texts using exact public vocabulary & TF-IDF
    X_fresh = featurise(texts, prep.vocab)
    tfidf = TfidfVectorizer(analyzer=ngrams, min_df=MIN_DF, sublinear_tf=True, dtype=np.float32).fit(
        data.vocab_pool(a.dataset)
    )
    T_fresh = tfidf.transform(texts).tocsr()

    writes = write_files(a.dataset)
    cfg = runner.frozen()["mlp"]
    rows = []

    # Keyword rules (K)
    kw_dir = data.ROOT / "keywords" / a.dataset
    for kf in sorted(kw_dir.glob("*_[0-9]*.json")):
        rec = json.loads(kf.read_text(encoding="utf-8"))
        if rec.get("status") != "ok":
            continue
        rules = keywords.parse(rec["reply"], spec.label_names)
        pred = keywords.predict(rules, texts)
        m = evaluate(y_fresh, np.eye(prep.n_classes)[pred])
        rows.append({"arm": "keyword_rules", "budget": "0", "seed": 0, "write": kf.stem, **m})

    # BoW & classic models
    for b in (0, 16, 64, 256, "all"):
        for s in a.seeds:
            idx = runner.labelled(prep, b, s)
            if b != 0:
                mr = random_init(len(prep.vocab), prep.n_classes, s)
                train(mr, prep.X_train[idx], prep.y_train[idx], cfg, s)
                rows.append({"arm": "random", "budget": str(b), "seed": s, "write": "",
                             **evaluate(y_fresh, predict_proba(mr, X_fresh))})

                lr = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(
                    prep.T_train[idx], prep.y_train[idx]
                )
                p_lr = np.zeros((len(y_fresh), prep.n_classes), dtype=np.float64)
                p_lr[:, lr.classes_] = lr.predict_proba(T_fresh)
                rows.append({"arm": "tfidf_lr_c1", "budget": str(b), "seed": s, "write": "",
                             **evaluate(y_fresh, p_lr)})

                nb = MultinomialNB(alpha=runner.frozen()["nb_alpha"]).fit(prep.T_train[idx], prep.y_train[idx])
                p_nb = np.zeros((len(y_fresh), prep.n_classes), dtype=np.float64)
                p_nb[:, nb.classes_] = nb.predict_proba(T_fresh)
                rows.append({"arm": "tfidf_nb", "budget": str(b), "seed": s, "write": "",
                             **evaluate(y_fresh, p_nb)})

            for wf in writes:
                rec = json.loads(wf.read_text(encoding="utf-8"))
                w = writer.parse(rec["reply"], prep.vocab, spec.label_names)
                mw = writer.build_model(w, s)
                if b != 0:
                    train(mw, prep.X_train[idx], prep.y_train[idx], cfg, s)
                rows.append({"arm": "written", "budget": str(b), "seed": s, "write": wf.stem,
                             **evaluate(y_fresh, predict_proba(mw, X_fresh))})

    # Optional GPU PhoBERT / DistilBERT check
    if a.with_bert:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from encoders import DEVICE, MODELS, VIETNAMESE, _encode, _predict, _texts, finetune
        from hybrid import _logits

        mid = MODELS["vi" if a.dataset in VIETNAMESE else "en"]
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        fresh_enc = _encode(tok, _texts(a.dataset, texts))
        train_raw = split.train["text"].tolist()
        for s in a.seeds:
            idx64 = runner.labelled(prep, 64, s)
            enc64 = _encode(tok, _texts(a.dataset, [train_raw[i] for i in idx64]))
            y64 = torch.from_numpy(prep.y_train[idx64].astype(np.int64))
            torch.manual_seed(s)
            m_e = AutoModelForSequenceClassification.from_pretrained(
                mid, num_labels=prep.n_classes, local_files_only=True
            ).to(DEVICE)
            finetune(m_e, enc64, y64, s)
            rows.append({"arm": "bert_E", "budget": "64", "seed": s, "write": "",
                         **evaluate(y_fresh, _predict(m_e, fresh_enc))})
            del m_e
            torch.cuda.empty_cache()

            wf = writes[s % len(writes)]
            rec = json.loads(wf.read_text(encoding="utf-8"))
            w = writer.parse(rec["reply"], prep.vocab, spec.label_names)
            teacher = writer.build_model(w, s)
            n = prep.X_train.shape[0]
            pool = np.random.default_rng(s).choice(n, min(4000, n), replace=False)
            soft = torch.softmax(_logits(teacher, prep.X_train[pool]), dim=1)
            pool_enc = _encode(tok, _texts(a.dataset, [train_raw[i] for i in pool]))
            torch.manual_seed(s)
            m_d = AutoModelForSequenceClassification.from_pretrained(
                mid, num_labels=prep.n_classes, local_files_only=True
            ).to(DEVICE)
            finetune(m_d, pool_enc, soft, s, steps=250)
            rows.append({"arm": "bert_D", "budget": "0", "seed": s, "write": wf.stem,
                         **evaluate(y_fresh, _predict(m_d, fresh_enc))})
            finetune(m_d, enc64, y64, s)
            rows.append({"arm": "bert_D", "budget": "64", "seed": s, "write": wf.stem,
                         **evaluate(y_fresh, _predict(m_d, fresh_enc))})
            del m_d
            torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    stem = a.out_stem or f"fresh_{a.dataset}"
    out_csv = a.out_dir / "results" / f"{stem}.csv"
    out_md = a.out_dir / "reports" / f"{stem}.md"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False)

    # Summary table
    cols = [c for c in ("macro_f1", "pr_auc", "recall_at_5fpr", "accuracy") if c in res.columns]
    per_seed = res.groupby(["arm", "budget", "seed"])[cols].mean().reset_index()
    summary = per_seed.groupby(["arm", "budget"])[cols].mean().round(3).reset_index()

    md = "\n".join(audit_lines + ["", "## Model performance on fresh data", "", summary.to_markdown(index=False), ""])
    out_md.write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {out_csv}\n-> {out_md}")


if __name__ == "__main__":
    main()
