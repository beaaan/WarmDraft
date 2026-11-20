"""Data cards for the registered datasets, plus the deep audit of the Vietnamese SMS set.

Writes reports/data_cards/<name>.md and reports/data_cards/vi_sms_audit.md.
Run after scripts/make_splits.py.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from warmdraft import data, runner
from warmdraft.dedup import cross_near_dups, exact_key, norm_key
from warmdraft.features import fit_vocab
from warmdraft.text import has_vi_diacritics, ngrams, normalise, tokens

OUT = data.ROOT / "reports" / "data_cards"


def md(df: pd.DataFrame, index: bool = True) -> str:
    return df.to_markdown(index=index, floatfmt=".3g")


def cross_near_hits(train: pd.Series, test: pd.Series) -> np.ndarray:
    """Keep the existing detector but bound the number of train shingle sets held at once."""
    hits = np.zeros(len(test), dtype=bool)
    chunk = 30_000
    for start in range(0, len(train), chunk):
        missing = np.flatnonzero(~hits)
        if not len(missing):
            break
        hits[missing] = cross_near_dups(train.iloc[start:start + chunk].tolist(), test.iloc[missing].tolist())
    return hits


def card(name: str) -> str:
    spec = data.SPECS[name]
    split = data.load(name, "tune" if name == "en_sms" else "official")
    pool = data.vocab_pool(name) if name == "vi_sms" else split.train["text"]
    vocab = fit_vocab(pool)
    vset = set(vocab.terms)
    names = list(spec.label_names)
    parts = {"train": split.train, "test (dev for en_sms)" if name == "en_sms" else "test": split.test}

    rows = []
    balance = pd.DataFrame(index=pd.Index(names, name="class"))
    for label, df in parts.items():
        lens = df["text"].map(lambda t: len(tokens(t)))
        total_grams = total_hits = no_hits = 0
        for text in df["text"]:
            grams = ngrams(text)
            hits = sum(g in vset for g in grams)
            total_grams += len(grams)
            total_hits += hits
            no_hits += hits == 0
        counts = np.bincount(df["label"], minlength=len(names))
        balance[label] = counts
        balance[f"{label} %"] = 100 * counts / len(df)
        row = {"split": label, "n": len(df), "empty/whitespace texts": int(df["text"].str.strip().eq("").sum())}
        row.update({"tokens mean": lens.mean(), "tokens median": lens.median(), "tokens p95": lens.quantile(0.95),
                    "% n-grams in vocab": 100 * total_hits / max(1, total_grams),
                    "% texts with no vocab hit": 100 * no_hits / len(df)})
        if spec.language == "vi":
            row["% without diacritics"] = 100 * (~df["text"].map(has_vi_diacritics)).mean()
        rows.append(row)
    stats = pd.DataFrame(rows).set_index("split")

    tr_keys = split.train["text"].map(exact_key)
    te_keys = split.test["text"].map(exact_key)
    exact_cross = te_keys.isin(set(tr_keys))
    labels = pd.concat([split.train["label"], split.test["label"]], ignore_index=True)
    keys = pd.concat([tr_keys, te_keys], ignore_index=True)
    conflicting_keys = int(labels.groupby(keys).nunique().gt(1).sum())
    templ_cross = split.test["text"].map(norm_key).isin(set(split.train["text"].map(norm_key)))
    near_cross = cross_near_hits(split.train["text"], split.test["text"])
    dup = pd.DataFrame({
        "check": ["exact duplicates within train (rows beyond the first; case and whitespace ignored)",
                  "test rows with an exact duplicate in train",
                  "test rows identical to a train row once numbers, links and masks are collapsed",
                  "test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)"],
        "count": [int(tr_keys.duplicated().sum()), int(exact_cross.sum()), int(templ_cross.sum()), int(near_cross.sum())],
    })
    dup["% of split"] = 100 * dup["count"] / [len(split.train), len(split.test), len(split.test), len(split.test)]

    lines = [f"# Data card: {name}", "",
             f"- Source: [{spec.repo}](https://huggingface.co/datasets/{spec.repo}) at revision `{spec.revision[:12]}`",
             f"- Language: {spec.language} · classes: {', '.join(names)} · role: {spec.role}",
             f"- Vocabulary: {len(vocab)} uni/bigrams (min df 2) fitted on {len(pool)} unlabelled train texts",
             "", "## Size, balance, length, coverage", "", stats.round(2).to_markdown(floatfmt="g"), "",
             balance.round(2).to_markdown(floatfmt="g"), "",
             "## Duplicates and leakage", "", md(dup.round(2), index=False), "",
             f"Distinct exact-text keys with conflicting labels across the combined train and test rows: {conflicting_keys}.",
             "Near matches use MinHash candidates verified by exact Jaccard; candidates can be missed. "
             "Cross-split counts are test rows, not pairs. Duplicate rows are retained.", ""]
    if name in {"vsmec", "vihsd"}:
        lines += ["Licence/access: the mirror lists CC BY-NC-SA 4.0. The [original UIT provider]"
                  "(https://nlp.uit.edu.vn/datasets) asks users to request permission; do not treat the "
                  "mirror as blanket authorisation.", ""]
    if name == "dbpedia14":
        lines += ["The official train and test sets are capped separately with seed 0 (8,000 train and 1,000 "
                  "test rows per class). Frozen row IDs: `data/splits/dbpedia14/official.json`. "
                  "Input text is the title followed by a period and the description.", ""]
    if name == "sst2":
        lines += ["Note: SST-2 train holds phrases from the parse trees, so short sub-phrases of validation sentences can "
                  "appear in train. Test = the 872-sentence validation split; Hub test labels are hidden.", ""]
    if name == "vi_ocd":
        dom = pd.crosstab(split.train["domain"], split.train["label"].map(dict(enumerate(names))))
        lines += ["## Train label by domain", "", md(dom), ""]
    return "\n".join(lines)


def _cv_auc(X, target: np.ndarray, folds) -> float:
    scores = []
    for tr, te in folds:
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], target[tr])
        scores.append(roc_auc_score(target[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(scores))


def batch_probe(frame: pd.DataFrame, groups: np.ndarray, target: np.ndarray, n_perm: int = 200) -> dict:
    """Can text alone tell one collection batch from the rest, within a single class?

    5-fold CV grouped by template (near duplicates never straddle folds). Null: the batch
    labels permuted across all rows, scored on the same folds. sklearn's permutation_test_score
    is not used because with `groups` it only shuffles inside groups, and most template
    groups are singletons, so its "null" equals the observed score.
    """
    from joblib import Parallel, delayed

    X = TfidfVectorizer(analyzer=ngrams, min_df=2, sublinear_tf=True).fit_transform(frame["text"]).tocsr()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(X, target, groups))
    score = _cv_auc(X, target, folds)
    rng = np.random.default_rng(0)
    perms = [rng.permutation(target) for _ in range(n_perm)]
    null = np.array(Parallel(n_jobs=runner.MAX_WORKERS)(delayed(_cv_auc)(X, t, folds) for t in perms))
    p = (1 + (null >= score).sum()) / (1 + n_perm)
    return {"n": len(target), "positives": int(target.sum()), "cv ROC-AUC": score,
            "null mean AUC": float(null.mean()), "null 95th pct": float(np.quantile(null, 0.95)), "p-value": p}


def vi_sms_audit() -> str:
    full = data.vi_sms_frame()
    groups_map = json.loads((data.SPLITS / "vi_sms" / "groups.json").read_text(encoding="utf-8"))["groups"]
    groups = full["id"].map(groups_map).to_numpy()
    lab = full["label"].map({0: "ham", 1: "spam_or_scam"})
    L = ["# Vietnamese SMS: deep audit", "",
         "Source: trannguyenthaituan/vietnamese_sms_dataset @ a90e2bd7e8df (CC BY 4.0, repo created 2026-08-03).", ""]

    # 1. Official split leakage
    tr, te = full[full.official == "train"], full[full.official == "test"]
    verb = te["text"].isin(set(tr["text"]))
    normed = te["text"].map(exact_key).isin(set(tr["text"].map(exact_key)))
    templ = te["text"].map(norm_key).isin(set(tr["text"].map(norm_key)))
    near = cross_near_dups(tr["text"].tolist(), te["text"].tolist())
    leak = pd.DataFrame({"check": ["test rows verbatim in train", "distinct verbatim messages",
                                   "test rows equal ignoring case and whitespace",
                                   "test rows equal once numbers, links and masks are collapsed",
                                   "test rows with a near duplicate in train (Jaccard ≥ 0.85)"],
                         "count": [int(verb.sum()), int(te.loc[verb, "text"].nunique()), int(normed.sum()), int(templ.sum()),
                                   int(near.sum())]})
    leak["% of test (597)"] = 100 * leak["count"] / len(te)
    L += ["## 1. Train/test leakage in the official split", "", md(leak.round(1), index=False), "",
          "The card's 94–96% baselines are 5-fold CV after Jaccard ≥ 0.85 dedup, not scores on this released split.", ""]

    # 2. Template groups
    sizes = pd.Series(groups).value_counts()
    multi = pd.Series(groups).map(sizes) > 1
    L += ["## 2. Near-duplicate (template) groups", "",
          f"- {len(sizes)} groups for {len(full)} messages; {int((sizes > 1).sum())} groups have more than one member, "
          f"covering {int(multi.sum())} messages.",
          f"- Largest groups: {', '.join(map(str, sizes.head(5).tolist()))} messages.",
          f"- Share of messages in multi-member groups: ham {100 * multi[full.label == 0].mean():.1f}%, "
          f"spam/scam {100 * multi[full.label == 1].mean():.1f}%.", ""]

    # 3. Collection batches
    ct = pd.crosstab(full["date"].dt.strftime("%Y-%m-%d").fillna("(blank/unparsed)"), lab)
    L += ["## 3. Label by collection batch (`date`, parsed day-first)", "",
          "`date` is undocumented and takes only 21 values, so it marks collection batches, not send dates. "
          "Most batches are close to a single class.", "", md(ct), ""]

    # 4. Surface artefacts
    feats = {
        "[TB] tag": full["text"].str.contains(r"\[TB\]", regex=True),
        "[QC] tag": full["text"].str.contains(r"\[QC\]", regex=True),
        "contains a link": full["text"].map(lambda t: "<url>" in normalise(t)),
        "no Vietnamese diacritics": ~full["text"].map(has_vi_diacritics),
        "message_id prefix COM": full["id"].str.startswith("COM_"),
        "message_id prefix TE": full["id"].str.startswith("TE_"),
        "message_id prefix NEW": full["id"].str.startswith("NEW_"),
    }
    art = pd.DataFrame({k: [int((v & (full.label == 0)).sum()), int((v & (full.label == 1)).sum())] for k, v in feats.items()},
                       index=["ham", "spam_or_scam"]).T
    L += ["## 4. Surface cues by label", "",
          "Carrier and lawful-ad tags are almost always ham, so a model can score well by spotting tags rather than scam content. "
          "Error analysis should check predictions on untagged ham.", "", md(art), ""]

    # 5. Within-class batch probe
    ham = full[(full.label == 0) & full["date"].notna()].reset_index(drop=True)
    spam = full[(full.label == 1) & full["date"].notna()].reset_index(drop=True)
    probes = {
        "ham only: 2026-08-03 vs other ham batches": batch_probe(ham, ham["id"].map(groups_map).to_numpy(),
                                                                 (ham["date"] == "2026-08-03").to_numpy().astype(int)),
        "spam only: 2026-07-22/24 vs other spam batches": batch_probe(spam, spam["id"].map(groups_map).to_numpy(),
                                                                      spam["date"].isin(pd.to_datetime(["2026-07-22", "2026-07-24"])).to_numpy().astype(int)),
    }
    pr = pd.DataFrame(probes).T
    L += ["## 5. Batch-confound probe (within one class)", "",
          "TF-IDF + logistic regression predicts the collection batch from text, inside a single class, with 5-fold CV grouped by "
          "template and a 200-permutation null. AUC well above the null means batches differ in source or style, so part of what a "
          "spam classifier learns on this data may be batch identity rather than scam content.", "", md(pr.round(3)), ""]

    # 6. Our splits
    rows = []
    for scheme in data.SCHEMES["vi_sms"]:
        s = data.load("vi_sms", scheme)
        rows.append({"scheme": scheme, "train": len(s.train), "train % spam": 100 * s.train.label.mean(),
                     "test": len(s.test), "test % spam": 100 * s.test.label.mean()})
    hb = json.loads((data.SPLITS / "vi_sms" / "heldout_batch.json").read_text(encoding="utf-8"))
    dg = json.loads((data.SPLITS / "vi_sms" / "dedup_grouped.json").read_text(encoding="utf-8"))
    L += ["## 6. Evaluation splits", "", md(pd.DataFrame(rows).round(1), index=False), "",
          f"- `dedup_grouped`: dropped {len(dg['dropped_exact_duplicates'])} exact duplicates, then 80/20 stratified by label and grouped by template.",
          f"- `heldout_batch`: test = batches {', '.join(hb['test_batches'])}; dropped {len(hb['dropped_train_template_overlap'])} "
          "train messages sharing a template with the test batches.",
          f"- Vocabulary for all three: fitted on the {len(data.vocab_pool('vi_sms'))} messages that are in train under every scheme.", ""]
    return "\n".join(L)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=data.SPECS, default=list(data.SPECS),
                        help="Generate only these cards (default: all)")
    datasets = parser.parse_args().datasets
    OUT.mkdir(parents=True, exist_ok=True)
    for name in datasets:
        text = card(name)
        (OUT / f"{name}.md").write_text(text, encoding="utf-8")
        print(text, "\n")
    if "vi_sms" in datasets:
        audit = vi_sms_audit()
        (OUT / "vi_sms_audit.md").write_text(audit, encoding="utf-8")
        print(audit)


if __name__ == "__main__":
    main()
