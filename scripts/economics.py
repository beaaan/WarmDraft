"""Cost-matched analysis (docs/PREREG.md): cost to target, value of a write in labels,
break-even volume against direct LLM classification, sensitivity to the label price,
and F1-vs-dollars curves.

Inputs: results/dense.csv, results/llm_costs.csv, writes/*/*.json, llm/*/*.json.
Outputs: reports/economics.md, reports/figures/cost_curves.png.
"""

from __future__ import annotations

import argparse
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
          ("vi_sms", "dedup_grouped"), ("vi_sms", "heldout_batch"), ("vsfc_topic", "official"), ("vsmec", "official"),
          ("vihsd", "official"), ("banking77", "official"), ("dbpedia14", "official")]
NEW_DATASETS = ("vsfc_topic", "vsmec", "vihsd", "banking77", "dbpedia14")  # PREREG extension: confirmatory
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
    split = data.load(name, scheme)
    test = split.test.set_index("id")["label"]
    C = split.n_classes
    f1s, f1s_all, per_msg, present_cls = [], [], [], []
    for r in llm_records(target, "direct"):
        if r["status"] != "ok":
            continue
        ids = list(r["labels"])
        yt, yp = test.loc[ids].to_numpy(), list(r["labels"].values())
        f1s.append(f1_score(yt, yp, average="macro"))
        f1s_all.append(f1_score(yt, yp, average="macro", labels=list(range(C)), zero_division=0))
        present_cls.append(len(set(yt) | set(yp)))
        per_msg.append(usd.loc[r["agent"], "usd"] / r["n"])
    if not f1s:
        return None
    return {"f1": float(np.mean(f1s)), "f1_all_c": float(np.mean(f1s_all)), "present_cls": min(present_cls),
            "n_classes": C, "usd_per_msg": float(np.mean(per_msg)), "n_llms": len(f1s)}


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


def headline(dense: pd.DataFrame, usd: pd.DataFrame, panels: list[tuple[str, str]] = PANELS, n_boot: int = 2000) -> pd.DataFrame:
    """Full WarmDraft recipe (B+C: written start + LLM-labelled pool) against human labels only (A).

    Cost to T90/T80 at every label price, plus a 95% CI and P(B+C cheaper) from resampling seeds
    (paired: one seed resample drives both arms). The target stays fixed at the full-sample value.
    A curve that never crosses below "all" pays for every training label.
    """
    d = dense.assign(budget=dense["budget"].astype(str))
    ps = d.groupby(["dataset", "scheme", "arm", "budget", "seed"])["macro_f1"].mean()
    rng = np.random.default_rng(0)
    rows = []
    for name, scheme in panels:
        p = ps.loc[(name, scheme)].unstack("seed")
        n_train = len(data.load(name, scheme).train)
        labels = np.array([n_labels(b, n_train) for b in GRID], dtype=float)
        llm = write_cost(name, usd) + pool_cost(name, usd)
        curves_ = {arm: p.reindex([(arm, b) for b in GRID]).to_numpy() for arm in ("random", "written_pseudo")}
        idx = rng.integers(0, p.shape[1], size=(n_boot, p.shape[1]))
        boot = {arm: np.nanmean(c[:, idx], axis=2) for arm, c in curves_.items()}  # (budgets, n_boot)
        point = {arm: np.nanmean(c, axis=1)[:, None] for arm, c in curves_.items()}
        full = point["random"][-1, 0]

        def labels_needed(m: np.ndarray, t: float) -> np.ndarray:
            hit = np.nan_to_num(m, nan=-1) >= t
            return labels[np.where(hit.any(0), hit.argmax(0), len(GRID) - 1)]

        for tname, frac in (("T90", 0.9), ("T80", 0.8)):
            t = frac * full
            for price in PRICES_VND:
                usd_per = price / VND_PER_USD
                ratio = lambda m: (labels_needed(m["random"], t) * usd_per) / (llm + labels_needed(m["written_pseudo"], t) * usd_per)
                r = ratio(boot)
                rows.append({"dataset / split": f"{name} / {scheme}", "target": tname, "price": price,
                             "A labels": int(labels_needed(point["random"], t)[0]),
                             "B+C labels": int(labels_needed(point["written_pseudo"], t)[0]),
                             "A $": labels_needed(point["random"], t)[0] * usd_per,
                             "B+C $": llm + labels_needed(point["written_pseudo"], t)[0] * usd_per,
                             "A/B+C": ratio(point)[0], "lo": np.percentile(r, 2.5), "hi": np.percentile(r, 97.5),
                             "P(B+C cheaper)": float((r > 1).mean())})
    return pd.DataFrame(rows)


def load_dense() -> pd.DataFrame:
    """The dense cost grid: the first six panels plus the extension datasets once they have run."""
    parts = [pd.read_csv(f) for f in (data.ROOT / "results" / n for n in ("dense.csv", "dense_ext.csv")) if f.exists()]
    return pd.concat(parts, ignore_index=True)


def p4_line(main: pd.DataFrame) -> str:
    """P4 (pre-registered): B+C reaches T90 more cheaply than A on every new dataset at the main price."""
    new = main[main["set"].str.startswith("new")]
    if new.empty:
        return ""
    cheaper = new["B+C $"] < new["A $"]
    verdict = "confirmed" if cheaper.all() else "not confirmed"
    held = ", ".join(n.replace(" / official", "") for n in new.loc[cheaper, "dataset / split"]) or "none"
    return (f"**P4** (B+C cheaper than A to T90 on every new dataset at {MAIN_PRICE:,} VND): **{verdict}**. "
            f"B+C is cheaper on {cheaper.sum()} of {len(new)} ({held}).")


def headline_section(h: pd.DataFrame, panels: list[tuple[str, str]], means: pd.Series, save_figs: bool = True) -> list[str]:
    """Report text and figure for the B+C-vs-A headline."""
    new = {f"{n} / official" for n in NEW_DATASETS}
    main = h[(h.price == MAIN_PRICE) & (h.target == "T90")].copy()
    main["set"] = np.where(main["dataset / split"].isin(new), "new (confirmatory, P4)", "original (exploratory)")
    t90 = h[h.target == "T90"]
    wins = t90.groupby("dataset / split")["P(B+C cheaper)"].min()
    ceiling = []
    for name, scheme in panels:
        m = means.loc[(name, scheme)]
        best = lambda arm: max(m[(arm, b)] for b in GRID if b != "all" and (arm, b) in m.index)
        ceiling.append({"dataset / split": f"{name} / {scheme}", "A best ≤1024 labels": round(best("random"), 3),
                        "B+C best ≤1024 labels": round(best("written_pseudo"), 3), "A all labels": round(m[("random", "all")], 3)})
    show = main[["dataset / split", "set", "A labels", "A $", "B+C labels", "B+C $", "A/B+C", "lo", "hi", "P(B+C cheaper)"]].copy()
    for c in ("A $", "B+C $"):
        show[c] = show[c].map(lambda v: f"${v:,.2f}")
    show["A/B+C"] = [f"{r:,.1f}× [{lo:,.1f}, {hi:,.1f}]" for r, lo, hi in zip(main["A/B+C"], main["lo"], main["hi"])]
    show = show.drop(columns=["lo", "hi"])

    if save_figs:
        fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(main)), 4.5))
        x = np.arange(len(main))
        ax.bar(x - 0.2, main["A $"], 0.4, label="A: human labels only", color="C0")
        ax.bar(x + 0.2, main["B+C $"], 0.4, label="B+C: LLM drafts weights + first labels", color="C1")
        ax.set_yscale("log")
        ax.set_xticks(x, [p.replace(" / official", "").replace(" / ", "\n") for p in main["dataset / split"]], fontsize=8)
        ax.set_ylabel(f"USD to reach T90 (label = {MAIN_PRICE:,} VND)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(data.ROOT / "reports" / "figures" / "headline_cost.png", dpi=150)
        plt.close(fig)

    return ["## Headline: the full WarmDraft recipe against human labels only", "",
            "B+C = the LLM writes the first layer **and** labels a 500-text pool; humans then add labels. A = human labels, "
            "random start. Cost to reach T90 (90% of A's all-label macro-F1). Ratio CI and P(B+C cheaper) come from "
            "2,000 paired resamples of the 10 seeds; the target is held fixed. Picking B+C as the headline was "
            "post hoc on the original six panels (logged in PREREG); on the five new datasets it is the "
            "pre-registered prediction P4.", "",
            show.to_markdown(index=False), "",
            p4_line(main), "",
            "Lowest P(B+C cheaper) at T90 across all four label prices: "
            + ", ".join(f"{s} panels {v:.4f}" for s, v in wins.groupby(
                np.where(wins.index.isin(new), "new", "original")).min().items())
            + ". T80 results (all prices) are in the full table below.", "",
            "![headline](figures/headline_cost.png)", "",
            "**Limits of the headline**, always reported with it:",
            "- On the Vietnamese original panels most of the saving comes from the LLM-labelled pool (C). C alone is "
            "cheaper than B+C there, so the written weights add little or nothing; see the strategy tables.",
            "- On the new datasets the saving comes from the written start (B), not the pool: under the frozen short "
            "schedule a random start trained on ≤1,024 labels (A) or on the 500-text pool (C) never reaches T90, so A "
            "is charged for the whole training set. Large ratios therefore compare a drafted classifier with an "
            "undertrained random one under this protocol; `reports/longtrain_ext.md` checks this with 4× training.",
            "- \"A needs all labels\" only means A misses T90 at 1,024, the largest dense budget. Measured crossings "
            "(`reports/prospective.md`, T1): A reaches T90 at 2,048 labels on AG News and SST-2 (frozen schedule) and "
            "at 1,536 on VSFC and VSMEC (4× training). At those crossings A costs $81.92 or $61.44, so the ratios "
            "fall to about 9× (AG News), 3× (SST-2), 82× (VSFC) and 84× (VSMEC; B+C costs from the frozen schedule).",
            "- Where the written start cannot reach T90 below all labels (ViHSD, Banking77), B+C costs A plus the LLM spend.",
            "- With enough human labels A overtakes B+C on some panels (ceiling table), and D (the LLM "
            "classifying every message) is more accurate than any bag-of-words model.", "",
            pd.DataFrame(ceiling).to_markdown(index=False), "",
            "### B+C against A, every target and price", "",
            h.assign(**{"A/B+C": h["A/B+C"].round(2), "lo": h["lo"].round(2), "hi": h["hi"].round(2),
                        "A $": h["A $"].round(2), "B+C $": h["B+C $"].round(2)}).to_markdown(index=False), ""]


def main(save_figs: bool = True) -> None:
    usd = costs()
    dense = load_dense()
    means = curves(dense)
    present = set(zip(dense["dataset"], dense["scheme"]))
    panels = [p for p in PANELS if p in present]
    lines = ["# Economics: which way of spending money reaches a usable classifier cheapest", "",
             f"Rules: `docs/PREREG.md`. Label price main value {MAIN_PRICE:,} VND (= ${MAIN_PRICE / VND_PER_USD:.3f}); "
             f"exchange rate {VND_PER_USD:,} VND/USD (assumption). LLM costs are the real $ reported by the omp session, "
             "including agent-harness overhead (biased against the LLM strategies).", ""]
    lines += headline_section(headline(dense, usd, panels), panels, means, save_figs=save_figs)

    # LLM unit costs
    unit_rows = []
    for name in dict.fromkeys(n for n, _ in panels):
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
    n_rows = int(np.ceil(len(panels) / 3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(16, 4.5 * n_rows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (name, scheme) in zip(axes.flat, panels):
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
            be_rows.append({"dataset / split": tag,
                            "D macro-F1 (200 sample)": (f"{d['f1']:.3f} ({d['present_cls']}/{d['n_classes']} cls; all-C {d['f1_all_c']:.3f})"
                                                        if d["present_cls"] < d["n_classes"] else round(d["f1"], 3)),
                            "best BoW macro-F1 (any strategy, any budget)": round(float(m.max()), 3),
                            "D $ per 1,000 msgs": round(1000 * d["usd_per_msg"], 3), "break-even volume vs B": verdict,
                            "cheapest T90 build, in D messages": f"{min(t90) / d['usd_per_msg']:,.0f}" if t90 else "—"})

        # Figure: F1 against total dollars
        if save_figs:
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
    if save_figs:
        axes.flat[0].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        out = data.ROOT / "reports" / "figures" / "cost_curves.png"
        fig.savefig(out, dpi=150)
    plt.close(fig)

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
              "building B is cheaper than running D, when B gets within 0.02 macro-F1 of D. "
              "Note: on Banking77, only 74 of 77 classes occur in the 200-text sample (`0.868` averages over present classes; "
              "`0.834` over all 77 classes with 0 for absent ones).", "",
              pd.DataFrame(be_rows).to_markdown(index=False), "",
              "![cost curves](figures/cost_curves.png)", ""]

    sel = dense[dense.arm == "select"]
    if len(sel):
        share = sel.groupby(["dataset", "scheme"])["chosen"].apply(lambda s: f"{100 * (s == 'written').mean():.0f}% written")
        lines += ["## Rule S: how often it picked the written start", "",
                  "Note (logged in `docs/PREREG.md` after review): on all five extension datasets (`banking77`, "
                  "`dbpedia14`, `vihsd`, `vsfc_topic`, `vsmec`), the rarest class in the first 16 stratified labels has "
                  "0 or 1 example on every seed (`k < 2`), so `_select_written()` could not run stratified CV and "
                  "defaulted to `random` (`0% written`). Rule S conclusions therefore apply only to the original six panels.", "",
                  share.to_frame("rule S choice").to_markdown(), ""]

    text = "\n".join(lines)
    (data.ROOT / "reports" / "economics.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figs", action="store_true", help="update reports/economics.md without rewriting PNG figures")
    main(save_figs=not ap.parse_args().no_figs)
