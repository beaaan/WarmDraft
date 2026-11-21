"""Error analysis for the report (descriptive, not pre-registered): reports/error_analysis.md.

A. Where the written model (W) and the encoder (E) disagree, at 16 and 64 labels (T10 probabilities).
B. Vocabulary coverage at zero labels: test texts that contain no written term, and how the written
   model (W@0) and its distilled BERT student (D@0) do on them (T11 probabilities).
C. Wrong-sign written terms on the binary sets: the write pushes a term toward one class, the
   training labels toward the other.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiment import write_files
from warmdraft import data, runner, writer

PROBA = data.ROOT / "runs" / "proba"
SEEDS = range(6)
BINARY = ("vi_sms", "vi_ocd", "sst2")


def _write(name: str, prep, s: int) -> writer.Written:
    rec = json.loads(write_files(name)[s].read_text(encoding="utf-8"))
    return writer.parse(rec["reply"], prep.vocab, data.SPECS[name].label_names)


def disagreement() -> pd.DataFrame:
    rows = []
    for name in data.EVAL_DATASETS:
        y = runner.prepare(name).y_test
        for b in (16, 64):
            agg = np.zeros(5)
            for s in SEEDS:
                z = np.load(PROBA / "hybrid" / f"{name}__{b}__{s}.npz")
                w, e = z["W"].argmax(1), z["E"].argmax(1)
                agree, dis = w == e, w != e
                agg += [agree.mean(), (w[agree] == y[agree]).mean(), (w[dis] == y[dis]).mean() if dis.any() else 0,
                        (e[dis] == y[dis]).mean() if dis.any() else 0, ((w[dis] != y[dis]) & (e[dis] != y[dis])).mean()
                        if dis.any() else 0]
            a = agg / len(SEEDS)
            rows.append({"dataset": name, "labels": b, "agree": f"{a[0]:.0%}", "acc. when agree": f"{a[1]:.2f}",
                         "W right when disagree": f"{a[2]:.0%}", "E right": f"{a[3]:.0%}", "both wrong": f"{a[4]:.0%}"})
    return pd.DataFrame(rows)


def coverage() -> pd.DataFrame:
    rows = []
    for name in data.EVAL_DATASETS:
        prep = runner.prepare(name)
        y = prep.y_test
        acc = {k: [] for k in ("Wc", "Wu", "Dc", "Du")}
        frac = []
        for s in SEEDS:
            touched = (_write(name, prep, s).W1 != 0).any(0)
            covered = np.asarray(prep.X_test[:, touched].sum(1)).ravel() > 0
            z = np.load(PROBA / "distill" / f"{name}__{s}.npz")
            w, d = z["W0"].argmax(1), z["D0"].argmax(1)
            frac.append(1 - covered.mean())
            for key, pred, mask in (("Wc", w, covered), ("Wu", w, ~covered), ("Dc", d, covered), ("Du", d, ~covered)):
                if mask.any():
                    acc[key].append((pred[mask] == y[mask]).mean())
        f = lambda k: f"{np.mean(acc[k]):.2f}" if acc[k] else "–"
        rows.append({"dataset": name, "texts with no written term": f"{np.mean(frac):.0%}",
                     "W@0 acc. (covered / not)": f"{f('Wc')} / {f('Wu')}", "D@0 acc. (covered / not)": f"{f('Dc')} / {f('Du')}"})
    return pd.DataFrame(rows)


def wrong_sign(name: str, top: int = 8) -> tuple[pd.DataFrame, str]:
    prep = runner.prepare(name)
    X, y = prep.X_train, prep.y_train
    n1 = np.asarray(X[y == 1].sum(0)).ravel()
    n0 = np.asarray(X[y == 0].sum(0)).ravel()
    prior = np.log((y == 1).sum() + 1) - np.log((y == 0).sum() + 1)
    emp = np.log(n1 + 1) - np.log(n0 + 1) - prior  # > 0: term is evidence for class 1 in the labels
    nets = []
    for s in SEEDS:
        w = _write(name, prep, s)
        nets.append((w.W2[1] - w.W2[0]) @ w.W1)  # linearised push toward class 1, ReLU ignored
    nets = np.array(nets)
    wrong = (np.sign(nets) * np.sign(emp) < 0) & (np.abs(emp) > 0.5) & (n0 + n1 >= 20)
    k = wrong.sum(0)
    order = np.lexsort((-(n0 + n1), -k))
    cls = data.SPECS[name].label_names
    rows = []
    for t in order[:top]:
        if k[t] < 3:  # at least half of the writes get the sign wrong
            break
        rows.append({"term": prep.vocab.terms[t], "writes with wrong sign (of 6)": int(k[t]),
                     "wrong writes push toward": cls[int(emp[t] < 0)], "labels say": cls[int(emp[t] > 0)],
                     f"train count ({cls[0]} / {cls[1]})": f"{int(n0[t])} / {int(n1[t])}"})
    note = ""
    if name == "vi_sms" and "<url>" in prep.vocab.terms:
        t = prep.vocab.terms.index("<url>")
        note = (f"`<url>`: {int(n0[t])} ham and {int(n1[t])} spam training messages contain a link; "
                f"{int((nets[:, t] > 0).sum())} of 6 writes push it toward spam (median push {np.median(nets[:, t]):+.2f}).")
    return pd.DataFrame(rows), note


def main() -> None:
    out = ["# Error analysis (descriptive, not pre-registered)", "",
           "Seeds 0–5, seed s uses write s, as in T10/T11. W = written model, E = fine-tuned encoder, D = BERT distilled from W@0.", "",
           "## A. Written model vs encoder: where they disagree", "",
           "Share of test texts where W and E predict the same class, and who is right when they do not. Mean over seeds.", "",
           disagreement().to_markdown(index=False), "",
           "## B. Vocabulary coverage at zero labels", "",
           "A text is covered if it contains at least one term the write gave a weight. Accuracy of W@0 and D@0 on "
           "covered and uncovered test texts. Mean over seeds.", "",
           coverage().to_markdown(index=False), "",
           "## C. Wrong-sign written terms (binary sets)", "",
           "Terms the write pushes toward one class (output weights × first-layer weights, ReLU ignored) while the training "
           "labels associate them with the other (|log-odds| > 0.5, at least 20 training texts). Sorted by how many of "
           "the 6 writes get the sign wrong (at least 3), then by frequency.", ""]
    for name in BINARY:
        table, note = wrong_sign(name)
        out += [f"### {name}", "", table.to_markdown(index=False) if len(table) else "No wrong-sign terms.", ""]
        if note:
            out += [note, ""]
    path = data.ROOT / "reports" / "error_analysis.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("->", path)


if __name__ == "__main__":
    main()
