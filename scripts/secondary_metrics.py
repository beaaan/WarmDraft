"""Secondary and co-primary metrics from the main grids: PR-AUC (all 11 panels) and recall@5%FPR (VI SMS).

Declared in PLAN.md and computed in results/main.csv and results/main_ext.csv, surfaced here
so macro-F1 results can be read alongside threshold-free ranking (PR-AUC) and low-FPR scam recall.
Outputs: reports/secondary_metrics.md.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from summarize import boot_ci
from warmdraft import data

BUDGETS = ("8", "16", "64", "256", "all")
PANELS = [
    ("vi_sms", "official"), ("vi_sms", "dedup_grouped"), ("vi_sms", "heldout_batch"),
    ("vi_ocd", "official"), ("sst2", "official"), ("ag_news", "official"),
    ("vsfc_topic", "official"), ("vsmec", "official"), ("vihsd", "official"),
    ("banking77", "official"), ("dbpedia14", "official"),
]


def _fmt_diff(d: np.ndarray) -> str:
    m = float(d.mean())
    blo, bhi = boot_ci(d)
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    crit = float(stats.t.ppf(0.975, df=len(d) - 1)) if len(d) > 1 else 0.0
    tlo, thi = m - crit * se, m + crit * se
    sig = "*" if (tlo > 0 or thi < 0) else ""
    return f"{m:+.3f} [{blo:+.3f}, {bhi:+.3f}]{sig}"


def paired_table(df: pd.DataFrame, metric: str, panels: list[tuple[str, str]]) -> pd.DataFrame:
    sub = df[df.arm.isin(["random", "written"]) & df.budget.isin(BUDGETS)]
    ps = sub.groupby(["dataset", "scheme", "arm", "budget", "seed"])[metric].mean().unstack("arm")
    rows = []
    for ds, sch in panels:
        row = {"panel": f"{ds} / {sch}"}
        for b in BUDGETS:
            g = ps.loc[(ds, sch, b)].dropna()
            row[b] = _fmt_diff((g["written"] - g["random"]).to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def raw_table(df: pd.DataFrame, metric: str, panels: list[tuple[str, str]]) -> pd.DataFrame:
    sub = df[df.arm.isin(["random", "written", "shuffled"]) & df.budget.isin(BUDGETS)]
    ps = sub.groupby(["dataset", "scheme", "arm", "budget", "seed"])[metric].mean()
    m = ps.groupby(["dataset", "scheme", "arm", "budget"]).mean()
    rows = []
    for ds, sch in panels:
        for arm in ("random", "written", "shuffled"):
            row = {"panel": f"{ds} / {sch}", "arm": arm}
            for b in BUDGETS:
                row[b] = f"{m[(ds, sch, arm, b)]:.3f}"
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    R = data.ROOT / "results"
    df = pd.concat([pd.read_csv(R / "main.csv", dtype={"budget": str}),
                    pd.read_csv(R / "main_ext.csv", dtype={"budget": str})], ignore_index=True)
    vi_panels = [("vi_sms", "official"), ("vi_sms", "dedup_grouped"), ("vi_sms", "heldout_batch")]

    lines = [
        "# Co-primary PR-AUC and VI SMS recall@5%FPR (main + main_ext)",
        "",
        "Generated from existing `results/main.csv` and `results/main_ext.csv` (10 seeds; written averaged over 6 writes "
        "within seed first). Paired difference cells show `mean [95% seed-bootstrap CI]`; `*` marks cells whose paired "
        "Student-t 95% CI (`df = 9`) also excludes 0.",
        "",
        "## 1. PR-AUC: paired written − random (all 11 panels)",
        "",
        "Unlike macro-F1 (where written beats random on all 11 panels at 8 labels), written **loses** on PR-AUC on "
        "`vi_sms / official` at every budget (−0.065 at 8 labels) and on `vi_sms / heldout_batch` at 8–16 labels "
        "(−0.070, −0.149). The 8-label macro-F1 gain on VI SMS is therefore a decision-threshold/balance effect rather "
        "than better score ranking. On the other 9 panels, PR-AUC tracks macro-F1 (+0.028 to +0.672 at 8 labels).",
        "",
        paired_table(df, "pr_auc", PANELS).to_markdown(index=False),
        "",
        "## 2. VI SMS scam recall at 5% false-positive rate (`recall_at_5fpr`)",
        "",
        "### Paired written − random",
        "",
        paired_table(df, "recall_at_5fpr", vi_panels).to_markdown(index=False),
        "",
        "### Mean recall@5%FPR by arm",
        "",
        raw_table(df, "recall_at_5fpr", vi_panels).to_markdown(index=False),
        "",
        "## 3. VI SMS PR-AUC by arm",
        "",
        raw_table(df, "pr_auc", vi_panels).to_markdown(index=False),
        "",
    ]
    out = data.ROOT / "reports" / "secondary_metrics.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
