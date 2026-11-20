"""Learning-curve figure, label-savings table, writer comparison and baseline comparison.

Inputs: results/main.csv (all arms) and results/baselines.csv (TF-IDF LR / NB).
Outputs: reports/figures/learning_curves.png, reports/analysis.md.

Label-savings rule: target = 90% of the random start's macro-F1 with all labels, per
dataset/split. For each model, report the smallest budget whose mean macro-F1 reaches the
target (first observed crossing), or "not reached". No interpolation or extrapolation. The
rule depends only on the random start, not on the written arms. It was fixed after the main
grid ran, which the report states.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from warmdraft import data

ORDER = ["8", "16", "32", "64", "128", "256", "512", "all"]
PANELS = [("vi_sms", "official"), ("vi_ocd", "official"), ("ag_news", "official"), ("sst2", "official"),
          ("vi_sms", "dedup_grouped"), ("vi_sms", "heldout_batch")]
TITLES = {("vi_sms", "official"): "VI SMS scam (official split)", ("vi_ocd", "official"): "UIT-ViOCD complaints",
          ("ag_news", "official"): "AG News topic", ("sst2", "official"): "SST-2 sentiment",
          ("vi_sms", "dedup_grouped"): "VI SMS (dedup, template-grouped)",
          ("vi_sms", "heldout_batch"): "VI SMS (held-out collection batches)"}
STYLE = {"written": ("C3", "-", "LLM-written start"), "random": ("C0", "-", "Random start"),
         "shuffled": ("C7", "--", "Written, shuffled words"), "sign_only": ("C1", ":", "Written, signs only"),
         "frozen_head": ("C2", "-.", "Written layer frozen"), "tfidf_lr": ("C4", "-", "TF-IDF + LR"),
         "tfidf_nb": ("C5", "-", "TF-IDF + NB")}


def per_seed(df: pd.DataFrame, key: str) -> pd.DataFrame:
    df = df.copy()
    df["budget"] = df["budget"].astype(str)
    return df.groupby(["dataset", "scheme", key, "budget", "seed"])["macro_f1"].mean().reset_index().rename(columns={key: "model"})


def load() -> pd.DataFrame:
    main = per_seed(pd.read_csv(data.ROOT / "results" / "main.csv"), "arm")
    base = pd.read_csv(data.ROOT / "results" / "baselines.csv")
    base = per_seed(base[base.model != "mlp_random"], "model")  # mlp_random == the random arm
    return pd.concat([main, base], ignore_index=True)


def curves(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
    for ax, (name, scheme) in zip(axes.flat, PANELS):
        g = df[(df.dataset == name) & (df.scheme == scheme) & df.budget.isin(ORDER)]
        for model, (color, ls, label) in STYLE.items():
            m = g[g.model == model].groupby("budget")["macro_f1"].agg(["mean", "std"]).reindex(ORDER)
            if m["mean"].isna().all():
                continue
            x = np.arange(len(ORDER))
            ax.plot(x, m["mean"], color=color, ls=ls, marker="o", ms=3, label=label, lw=2 if model in ("written", "random") else 1.2)
            ax.fill_between(x, m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0), color=color, alpha=0.08)
        ax.set_xticks(range(len(ORDER)), ORDER)
        ax.set_title(TITLES[(name, scheme)])
        ax.set_xlabel("labelled examples")
        ax.set_ylabel("test macro-F1")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = data.ROOT / "reports" / "figures" / "learning_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("->", out)


def savings(df: pd.DataFrame) -> str:
    rows = []
    for name, scheme in PANELS:
        g = df[(df.dataset == name) & (df.scheme == scheme)]
        means = g.groupby(["model", "budget"])["macro_f1"].mean()
        target = 0.9 * means.loc[("random", "all")]
        row = {"dataset / split": f"{name} / {scheme}", "target F1": f"{target:.3f}"}
        for model in ("random", "written", "sign_only", "frozen_head", "shuffled", "tfidf_lr", "tfidf_nb"):
            hit = next((b for b in ORDER if (model, b) in means.index and means.loc[(model, b)] >= target), None)
            row[STYLE[model][2]] = hit or "not reached"
        rows.append(row)
    return pd.DataFrame(rows).to_markdown(index=False)


def writer_table(main: pd.DataFrame) -> str:
    w = main[main.arm == "written"].copy()
    w["llm"] = w["write"].str.split("_").str[0]
    w["budget"] = w["budget"].astype(str)
    t = w[w.budget.isin(["0", "16", "64", "256"])].groupby(["dataset", "scheme", "llm", "budget"])["macro_f1"].mean().unstack()
    return t.reindex(columns=["0", "16", "64", "256"]).round(3).to_markdown()


def best_baseline(df: pd.DataFrame) -> str:
    rows = []
    for name, scheme in PANELS:
        g = df[(df.dataset == name) & (df.scheme == scheme)]
        means = g.groupby(["model", "budget"])["macro_f1"].mean()
        for b in ("8", "16", "64", "256"):
            classic = max(means.get(("tfidf_lr", b), np.nan), means.get(("tfidf_nb", b), np.nan))
            rows.append({"dataset / split": f"{name} / {scheme}", "labels": b, "best of LR/NB": round(classic, 3),
                         "random MLP": round(means[("random", b)], 3), "written MLP": round(means[("written", b)], 3),
                         "written − best classic": round(means[("written", b)] - classic, 3)})
    return pd.DataFrame(rows).to_markdown(index=False)


def main() -> None:
    df = load()
    curves(df)
    raw = pd.read_csv(data.ROOT / "results" / "main.csv")
    text = "\n".join([
        "# Analysis of the main grid", "",
        "![learning curves](figures/learning_curves.png)", "",
        "## Labels needed to reach 90% of the random start's full-data macro-F1", "",
        "First budget whose mean macro-F1 over seeds reaches the target; no interpolation. The 90% rule uses only the random "
        "start and was fixed after the main grid ran.", "", savings(df), "",
        "## Written start against the best classic baseline (TF-IDF + LR or NB)", "", best_baseline(df), "",
        "## Written start by writer LLM (mean macro-F1 over 3 writes x 10 seeds)", "", writer_table(raw), "",
    ])
    out = data.ROOT / "reports" / "analysis.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
