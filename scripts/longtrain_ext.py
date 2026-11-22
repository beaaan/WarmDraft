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

    f1_tables, rows, sc_rows = [], [], []
    extra_x4_dfs = []
    for fname in ("p3_crossing_x4.csv", "p4_vihsd_t1.csv"):
        fp = data.ROOT / "results" / fname
        if fp.exists():
            extra_x4_dfs.append(pd.read_csv(fp).assign(budget=lambda d: d["budget"].astype(str)))
    p3_x4 = pd.concat(extra_x4_dfs, ignore_index=True) if extra_x4_dfs else None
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

        # Self-consistent 4x T90 sensitivity (added after review: VSMEC 4x random@all jumps 0.397 -> 0.471)
        t90_4x = 0.9 * m[("random", "all")]
        sc = {"dataset": name, "4x random@all": round(m[("random", "all")], 3), "T90 (4x)": round(t90_4x, 3)}
        spend_4x = {}
        for arm, code in ARMS.items():
            hit = next((b for b in LT if (arm, b) in m.index and m[(arm, b)] >= t90_4x), "all")
            # For A on VSFC/VSMEC/ViHSD, also check measured 4x crossings (1536..12288) if available
            if arm == "random" and hit == "all" and p3_x4 is not None and name in set(p3_x4.dataset):
                ext_m = p3_x4[p3_x4.dataset == name].groupby("budget")["macro_f1"].mean()
                for eb in ("1536", "2048", "3072", "4096", "6144", "8192", "12288"):
                    if eb in ext_m.index and ext_m[eb] >= t90_4x:
                        hit = eb
                        break
            spend_4x[code] = llm[code] + n_labels(hit, n_train) * per
            sc[f"{code} labels"] = hit
        sc["A $"] = f"${spend_4x['A']:,.2f}"
        sc["B+C $"] = f"${spend_4x['B+C']:,.2f}"
        sc["A/B+C (self-consistent 4x)"] = f"{spend_4x['A'] / spend_4x['B+C']:.1f}×"
        sc_rows.append(sc)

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
        "## Sensitivity: self-consistent 4× T90 (`0.9 × random_4x@all`, added after review)",
        "",
        "On VSMEC, 4× training raises `random@all` from 0.397 to 0.471 (+0.074), so the frozen T90 (0.357) is only 75.8% "
        "of 4× full-data F1. Recomputing T90 from each dataset's 4× `random@all` (and incorporating T1's measured 4× "
        "crossings at 1,536–4,096 labels for VSFC and VSMEC) collapses VSMEC's ratio from 305×/84× to 2.9×:",
        "",
        pd.DataFrame(sc_rows).to_markdown(index=False),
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
