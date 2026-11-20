"""Extension report: P1 and P2 verdicts, learning curves and label savings on the new datasets.

Inputs: results/main.csv (first four datasets) and results/main_ext.csv (five new datasets).
Outputs: reports/extension.md, reports/figures/learning_curves_ext.png.

P1 and P2 are scored exactly as `docs/PREREG.md` (extension) states them. Operational reading,
fixed before main_ext.csv was opened:
- P1a: mean (written − random) macro-F1 at 8 labels > 0 on all five new datasets; the 95% seed-bootstrap
  CI is reported next to it.
- P1b: the two largest gains are {banking77, dbpedia14} and the two smallest are {vsmec, vihsd}.
- P2: Spearman ρ between number of classes and the 8-label gain across all nine official splits is > 0.
Gains are paired on seed after averaging the written arm over writes.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from summarize import boot_ci
from warmdraft import data

NEW = ["vsfc_topic", "vsmec", "vihsd", "banking77", "dbpedia14"]
TITLES = {"vsfc_topic": "UIT-VSFC topic (4)", "vsmec": "UIT-VSMEC emotion (7)", "vihsd": "UIT-ViHSD hate speech (3)",
          "banking77": "Banking77 intent (77)", "dbpedia14": "DBpedia-14 topic (14)"}
ORDER = ["8", "16", "32", "64", "128", "256", "512", "all"]
STYLE = {"written": ("C3", "-", "LLM-written start"), "random": ("C0", "-", "Random start"),
         "shuffled": ("C7", "--", "Written, shuffled words"), "sign_only": ("C1", ":", "Written, signs only"),
         "frozen_head": ("C2", "-.", "Written layer frozen")}


def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.scheme == "official"].copy()
    df["budget"] = df["budget"].astype(str)
    return df.groupby(["dataset", "arm", "budget", "seed"])["macro_f1"].mean().reset_index()


def gain(g: pd.DataFrame, budget: str) -> np.ndarray:
    w = g[(g.arm == "written") & (g.budget == budget)].set_index("seed")["macro_f1"]
    r = g[(g.arm == "random") & (g.budget == budget)].set_index("seed")["macro_f1"]
    return (w - r).dropna().to_numpy()


def gains_table(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in data.EVAL_DATASETS:
        g = ps[ps.dataset == name]
        if g.empty:
            continue
        d = gain(g, "8")
        lo, hi = boot_ci(d)
        rows.append({"dataset": name, "classes": len(data.SPECS[name].label_names), "new": name in NEW,
                     "gain@8": d.mean(), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def by_llm(raw: pd.DataFrame) -> pd.DataFrame:
    """8-label gain per LLM (written averaged over that LLM's writes), paired on seed."""
    raw = raw[(raw.scheme == "official") & (raw.budget.astype(str) == "8")]
    rnd = raw[raw.arm == "random"].groupby(["dataset", "seed"])["macro_f1"].mean()
    w = raw[raw.arm == "written"].copy()
    w["llm"] = w["write"].str.split("_").str[0]
    w = w.groupby(["dataset", "llm", "seed"])["macro_f1"].mean()
    d = (w - rnd).dropna().groupby(["dataset", "llm"]).mean().unstack("llm")
    return d.reindex([n for n in NEW if n in d.index])


def savings(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in NEW:
        g = ps[ps.dataset == name]
        means = g.groupby(["arm", "budget"])["macro_f1"].mean()
        target = 0.9 * means[("random", "all")]
        row = {"dataset": name, "target (90% of random@all)": round(target, 3)}
        for arm in ("random", "written"):
            row[arm] = next((b for b in ORDER if (arm, b) in means.index and means[(arm, b)] >= target), "not reached")
        rows.append(row)
    return pd.DataFrame(rows)


def curves(ps: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, name in zip(axes.flat, NEW):
        g = ps[(ps.dataset == name) & ps.budget.isin(ORDER)]
        x = np.arange(len(ORDER))
        for arm, (color, ls, label) in STYLE.items():
            m = g[g.arm == arm].groupby("budget")["macro_f1"].agg(["mean", "std"]).reindex(ORDER)
            if m["mean"].isna().all():
                continue
            ax.plot(x, m["mean"], color=color, ls=ls, marker="o", ms=3, label=label, lw=2 if arm in ("written", "random") else 1.2)
            ax.fill_between(x, m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0), color=color, alpha=0.08)
        ax.set_xticks(range(len(ORDER)), ORDER)
        ax.set_title(TITLES[name])
        ax.set_xlabel("labelled examples")
        ax.set_ylabel("test macro-F1")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8, loc="lower right")
    axes.flat[-1].axis("off")
    fig.tight_layout()
    out = data.ROOT / "reports" / "figures" / "learning_curves_ext.png"
    fig.savefig(out, dpi=150)
    print("->", out)


def main() -> None:
    old = pd.read_csv(data.ROOT / "results" / "main.csv")
    ext = pd.read_csv(data.ROOT / "results" / "main_ext.csv")
    ps = per_seed(pd.concat([old, ext], ignore_index=True))
    gt = gains_table(ps)
    new = gt[gt.new].set_index("dataset")

    p1a = bool((new["gain@8"] > 0).all())
    order = new["gain@8"].sort_values()
    p1b = set(order.index[-2:]) == {"banking77", "dbpedia14"} and set(order.index[:2]) == {"vsmec", "vihsd"}
    rho, p = spearmanr(gt["classes"], gt["gain@8"])
    p2 = bool(rho > 0)

    show = gt.assign(**{"gain@8 [95% CI]": gt.apply(lambda r: f"{r['gain@8']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1)})
    show = show[["dataset", "classes", "new", "gain@8 [95% CI]"]]
    verdict = lambda ok: "confirmed" if ok else "not confirmed"
    text = "\n".join([
        "# Extension: five harder datasets",
        "",
        "Rules: `docs/PREREG.md` (extension, P1, P2). Sources: `results/main.csv`, `results/main_ext.csv`. Official splits; written arms averaged over writes, then paired with random on seed.",
        "",
        "## Predictions",
        "",
        f"- **P1a** (gain at 8 labels > 0 on all five new datasets): **{verdict(p1a)}**.",
        f"- **P1b** (largest on banking77 and dbpedia14, smallest on vsmec and vihsd): **{verdict(p1b)}**. Observed order, smallest to largest: {', '.join(order.index)}.",
        f"- **P2** (Spearman ρ of gain at 8 vs number of classes across nine datasets > 0): ρ = {rho:+.2f} (p = {p:.3f}, n = {len(gt)}): **{verdict(p2)}**.",
        "",
        "## Written − random macro-F1 at 8 labels",
        "",
        show.to_markdown(index=False),
        "",
        "Per LLM (new datasets):",
        "",
        by_llm(ext).round(3).to_markdown(),
        "",
        "## Label savings (new datasets)",
        "",
        "Smallest grid budget whose mean macro-F1 reaches 90% of the random start's all-label F1 (same rule as `reports/analysis.md`).",
        "",
        savings(ps).to_markdown(index=False),
        "",
        "![learning curves](figures/learning_curves_ext.png)",
        "",
        "Full per-arm tables with paired CIs: `reports/main_ext.md`.",
        "",
    ])
    curves(ps)
    out = data.ROOT / "reports" / "extension.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
