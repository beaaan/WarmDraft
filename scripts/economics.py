"""Cost-matched analysis (docs/PREREG.md): cost to target, value of a write in labels,
break-even volume against direct LLM classification, sensitivity to the label price,
and F1-vs-dollars curves.

Inputs: results/dense.csv, results/llm_costs.csv, writes/*/*.json, llm/*/*.json.
Outputs: reports/economics.md, reports/figures/cost_curves.png.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from warmdraft import data

VND_PER_USD = 25_000
PRICES_VND = (500, 1_000, 2_000, 3_000)
MAIN_PRICE = 1_000
GRID = ["0", "8", "12", "18", "27", "40", "60", "90", "135", "200", "300", "450", "675", "1024", "all"]
PANELS = [("vi_sms", "official"), ("vi_ocd", "official"), ("ag_news", "official"), ("sst2", "official"),
          ("vi_sms", "dedup_grouped"), ("vi_sms", "heldout_batch")]
STRATS = {  # code: (arm in dense.csv, label, colour)
    "A": ("random", "A: human labels only", "C0"),
    "B": ("written", "B: LLM-written start", "C3"),
    "C": ("pseudo", "C: LLM-labelled pool", "C2"),
    "B+C": ("written_pseudo", "B+C: written start + LLM pool", "C1"),
    "S": ("select", "S: pick start with 16 labels", "C4"),
}
LLMS = ("opus", "astra")


def costs() -> pd.DataFrame:
    return pd.read_csv(data.ROOT / "results" / "llm_costs.csv").set_index("agent")


def write_cost(name: str, usd: pd.DataFrame) -> float:
    """$ per accepted write for a dataset: all write spend (rejected writes included) divided by
    the accepted writes, per LLM, then averaged over both LLMs."""
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in (data.ROOT / "writes" / name).glob("*_[0-9]*.json")]
    per_llm = []
    for llm in LLMS:
        mine = [r for r in recs if r["llm"] == llm]
        per_llm.append(sum(usd.loc[r["agent"], "usd"] for r in mine) / sum(r["status"] == "ok" for r in mine))
    return float(np.mean(per_llm))


def llm_records(target: str, kind: str) -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted((data.ROOT / "llm" / target).glob(f"{kind}_*_*.json"))]


def pool_cost(name: str, usd: pd.DataFrame) -> float:
    """$ to label the 500-text pool, averaged over both LLMs."""
    per_llm = {}
    for r in llm_records(name, "label"):
        per_llm[r["llm"]] = per_llm.get(r["llm"], 0.0) + usd.loc[r["agent"], "usd"]
    return float(np.mean(list(per_llm.values())))


def direct(name: str, scheme: str, usd: pd.DataFrame) -> dict | None:
    """Macro-F1 on the 200-text sample and $ per message, averaged over both LLMs (None: no batch)."""
    target = name if scheme == "official" else f"{name}__{scheme}"
    test = data.load(name, scheme).test.set_index("id")["label"]
    f1s, per_msg = [], []
    for r in llm_records(target, "direct"):
        if r["status"] != "ok":
            continue
        ids = list(r["labels"])
        f1s.append(f1_score(test.loc[ids].to_numpy(), list(r["labels"].values()), average="macro"))
        per_msg.append(usd.loc[r["agent"], "usd"] / r["n"])
    if not f1s:
        return None
    return {"f1": float(np.mean(f1s)), "usd_per_msg": float(np.mean(per_msg)), "n_llms": len(f1s)}


def curves(dense: pd.DataFrame) -> pd.DataFrame:
    """Mean macro-F1 per (dataset, scheme, strategy, budget); writes/LLMs averaged within seed first."""
    d = dense.copy()
    d["budget"] = d["budget"].astype(str)
    per_seed = d.groupby(["dataset", "scheme", "arm", "budget", "seed"])["macro_f1"].mean().reset_index()
    return per_seed.groupby(["dataset", "scheme", "arm", "budget"])["macro_f1"].mean()


def n_labels(budget: str, n_train: int) -> int:
    return n_train if budget == "all" else int(budget)


def first_crossing(m: pd.Series, arm: str, target: float) -> str | None:
    return next((b for b in GRID if (arm, b) in m.index and m[(arm, b)] >= target), None)


def main() -> None:
    usd = costs()
    dense = pd.read_csv(data.ROOT / "results" / "dense.csv")
    means = curves(dense)
    lines = ["# Economics: which way of spending money reaches a usable classifier cheapest", "",
             f"Rules: `docs/PREREG.md`. Label price main value {MAIN_PRICE:,} VND (= ${MAIN_PRICE / VND_PER_USD:.3f}); "
             f"exchange rate {VND_PER_USD:,} VND/USD (assumption). LLM costs are the real $ reported by the omp session, "
             "including agent-harness overhead (biased against the LLM strategies).", ""]

    # LLM unit costs
    unit_rows = []
    for name in data.EVAL_DATASETS:
        gold = data.load(name).train.set_index("id")["label"]
        row = {"dataset": name, "one write ($)": round(write_cost(name, usd), 3),
               "label 500-text pool ($)": round(pool_cost(name, usd), 3)}
        for llm in LLMS:
            got = {i: y for r in llm_records(name, "label") if r["llm"] == llm and r["status"] == "ok"
                   for i, y in r["labels"].items()}
            row[f"pool label accuracy, {llm}"] = round(float(np.mean([gold[i] == y for i, y in got.items()])), 3)
        unit_rows.append(row)
    lines += ["## LLM unit costs (mean of Opus 5.5 and GPT-6.2-Astra)", "", pd.DataFrame(unit_rows).to_markdown(index=False), ""]

    cost_rows, value_rows, be_rows, sens_rows = [], [], [], []
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (name, scheme) in zip(axes.flat, PANELS):
        m = means.loc[(name, scheme)]
        n_train = len(data.load(name, scheme).train)
        llm_cost = {"A": 0.0, "B": write_cost(name, usd), "C": pool_cost(name, usd), "S": write_cost(name, usd)}
        llm_cost["B+C"] = llm_cost["B"] + llm_cost["C"]
        full = m[("random", "all")]
        targets = {"T90": 0.9 * full, "T80": 0.8 * full}
        tag = f"{name} / {scheme}"

        # Cost to target at the main price
        for tname, t in targets.items():
            row = {"dataset / split": tag, "target": f"{tname} = {t:.3f}"}
            for code, (arm, _, _) in STRATS.items():
                b = first_crossing(m, arm, t)
                row[code] = "not reached" if b is None else \
                    f"${llm_cost[code] + n_labels(b, n_train) * MAIN_PRICE / VND_PER_USD:.2f} ({b} labels)"
            cost_rows.append(row)

        # Sensitivity: cheapest strategy to T90 at each price
        for p in PRICES_VND:
            best = None
            for code, (arm, _, _) in STRATS.items():
                b = first_crossing(m, arm, targets["T90"])
                if b is None:
                    continue
                c = llm_cost[code] + n_labels(b, n_train) * p / VND_PER_USD
                key = (round(c, 6), n_labels(b, n_train))
                if best is None or key < best[0]:
                    best = (key, code, c)
            sens_rows.append({"dataset / split": tag, "price (VND/label)": p,
                              "cheapest to T90": "none" if best is None else f"{best[1]} (${best[2]:.2f})"})

        # Value of a write in labels
        row = {"dataset / split": tag}
        for b in ("8", "18", "40", "90", "200"):
            if ("written", b) not in m.index:
                continue
            need = next((r for r in GRID if r != "all" and m.get(("random", r), -1) >= m[("written", b)]), None)
            row[f"at {b}"] = f"≥ {1024 - int(b)}" if need is None else str(max(0, int(need) - int(b)))
        value_rows.append(row)

        # Break-even volume against direct LLM classification
        d = direct(name, scheme, usd)
        if d:
            b = first_crossing(m, "written", d["f1"] - 0.02)
            if b is None:
                verdict = f"B never gets within 0.02 of D (B best {m.xs('written').max():.3f})"
            else:
                cost_b = llm_cost["B"] + n_labels(b, n_train) * MAIN_PRICE / VND_PER_USD
                verdict = f"{cost_b / d['usd_per_msg']:,.0f} messages (B: {b} labels, ${cost_b:.2f})"
            # Secondary (added after seeing that B never gets within 0.02 of D): what the quality gap
            # buys. Cheapest T90 build at the main price, expressed in messages D could classify for it.
            t90 = [llm_cost[c] + n_labels(bb, n_train) * MAIN_PRICE / VND_PER_USD
                   for c, (arm, _, _) in STRATS.items() if (bb := first_crossing(m, arm, targets["T90"])) is not None]
            be_rows.append({"dataset / split": tag, "D macro-F1 (200 sample)": round(d["f1"], 3),
                            "best BoW macro-F1 (any strategy, any budget)": round(float(m.max()), 3),
                            "D $ per 1,000 msgs": round(1000 * d["usd_per_msg"], 3), "break-even volume vs B": verdict,
                            "cheapest T90 build, in D messages": f"{min(t90) / d['usd_per_msg']:,.0f}" if t90 else "—"})

        # Figure: F1 against total dollars
        for code, (arm, label, colour) in STRATS.items():
            pts = [(llm_cost[code] + n_labels(b, n_train) * MAIN_PRICE / VND_PER_USD, m[(arm, b)])
                   for b in GRID if (arm, b) in m.index]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, marker="o", ms=3, color=colour, label=label, lw=2 if code in ("A", "B") else 1.2)
        if d:
            ax.axhline(d["f1"], color="k", ls=":", lw=1, label="D: LLM classifies every message")
        ax.axhline(targets["T90"], color="grey", ls="--", lw=0.8, label="T90 target")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlim(left=0)
        ax.set_title(f"{name} / {scheme}")
        ax.set_xlabel(f"total cost to build (USD, label = {MAIN_PRICE:,} VND)")
        ax.set_ylabel("test macro-F1")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out = data.ROOT / "reports" / "figures" / "cost_curves.png"
    fig.savefig(out, dpi=150)

    lines += ["## Cost to reach the target (main price)", "",
              "Cell: total $ (human labels needed). First crossing on the dense grid, no interpolation.", "",
              pd.DataFrame(cost_rows).to_markdown(index=False), "",
              "## Cheapest strategy to T90 at each label price", "",
              pd.DataFrame(sens_rows).pivot(index="dataset / split", columns="price (VND/label)", values="cheapest to T90").to_markdown(), "",
              "## Value of one write, in human labels", "",
              "Extra labels the random start needs to match the written start's mean F1 at that budget.", "",
              pd.DataFrame(value_rows).to_markdown(index=False), "",
              "## Break-even volume against direct LLM classification (D)", "",
              "D pays per message forever; the BoW model costs ≈0 per message after it is built. Volume above which "
              "building B is cheaper than running D, when B gets within 0.02 macro-F1 of D.", "",
              pd.DataFrame(be_rows).to_markdown(index=False), "",
              "![cost curves](figures/cost_curves.png)", ""]

    sel = dense[dense.arm == "select"]
    if len(sel):
        share = sel.groupby(["dataset", "scheme"])["chosen"].apply(lambda s: f"{100 * (s == 'written').mean():.0f}% written")
        lines += ["## Rule S: how often it picked the written start", "", share.to_frame("rule S choice").to_markdown(), ""]

    text = "\n".join(lines)
    (data.ROOT / "reports" / "economics.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
