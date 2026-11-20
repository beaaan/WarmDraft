"""Robustness check: do the new-dataset cost ratios survive 4x longer training? (PREREG extension change log.)

Inputs: results/longtrain_ext.csv (4x steps/epochs, seeds 0-4), results/dense_ext.csv (frozen schedule, for T90).
Output: reports/longtrain_ext.md.

T90 is the frozen-schedule target from reports/economics.md (0.9 x random start's all-label F1). For each arm
we take the first budget whose mean F1 reaches it under 4x training (no interpolation; "all" when never) and
price it like the economics report. Descriptive only: P1-P4 and the headline keep their frozen-schedule values.
"""

from __future__ import annotations

import pandas as pd

from economics import MAIN_PRICE, NEW_DATASETS, VND_PER_USD, costs, headline, load_dense, n_labels, pool_cost, write_cost
from warmdraft import data

LT = ["0", "16", "64", "256", "512", "1024", "all"]
ARMS = {"random": "A", "written": "B", "pseudo": "C", "written_pseudo": "B+C"}


def main() -> None:
    usd = costs()
    lt = pd.read_csv(data.ROOT / "results" / "longtrain_ext.csv").assign(budget=lambda d: d["budget"].astype(str))
    dense = load_dense()
    dense = dense[dense.dataset.isin(NEW_DATASETS)].assign(budget=lambda d: d["budget"].astype(str))
    frozen = headline(dense, usd, [(n, "official") for n in NEW_DATASETS])
    frozen = frozen[(frozen.target == "T90") & (frozen.price == MAIN_PRICE)].set_index("dataset / split")
    per = MAIN_PRICE / VND_PER_USD

    f1_tables, rows = [], []
    for name in NEW_DATASETS:
        ps = lt[lt.dataset == name].groupby(["arm", "budget", "seed"])["macro_f1"].mean()
        m = ps.groupby(["arm", "budget"]).mean()
        sd = ps.groupby(["arm", "budget"]).std()
        full = dense[(dense.dataset == name) & (dense.arm == "random") & (dense.budget == "all")]["macro_f1"].mean()
        t90 = 0.9 * full
        n_train = len(data.load(name).train)
        llm = {"A": 0.0, "B": write_cost(name, usd), "C": pool_cost(name, usd)}
        llm["B+C"] = llm["B"] + llm["C"]
        row = {"dataset": name, "T90": round(t90, 3)}
        spend = {}
        for arm, code in ARMS.items():
            hit = next((b for b in LT if (arm, b) in m.index and m[(arm, b)] >= t90), "all")
            spend[code] = llm[code] + n_labels(hit, n_train) * per
            row[f"{code} labels"] = hit
        row["A/B+C (4x)"] = round(spend["A"] / spend["B+C"], 1)
        row["A/B+C (frozen)"] = round(frozen.loc[f"{name} / official", "A/B+C"], 1)
        rows.append(row)
        cells = (m.map("{:.3f}".format) + " ± " + sd.map("{:.3f}".format)).unstack("budget").reindex(columns=LT)
        f1_tables += [f"### {name} (T90 = {t90:.3f})", "", cells.reindex(list(ARMS)).fillna("—").to_markdown(), ""]

    text = "\n".join([
        "# Robustness: cost to T90 with 4× training on the new datasets",
        "",
        "Rules: `docs/PREREG.md`, extension change log (descriptive check, added after the frozen-schedule grids). "
        "4× steps and epochs, seeds 0–4. T90 is the frozen-schedule target. "
        f"Label price {MAIN_PRICE:,} VND. The labels columns give the first grid budget at which the arm reaches T90; "
        "pool labels count as LLM spend.",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        "## Test macro-F1 under 4× training (mean ± SD over 5 seeds)",
        "",
        *f1_tables,
    ])
    out = data.ROOT / "reports" / "longtrain_ext.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
