"""Training-dynamics analysis (docs/PREREG.md, extension: D1-D4 and prediction P3).

Input: results/<tag>.csv from `experiment.py --trace --arms random written`, one or more tags
(default: dynamics dynamics_ext; missing files are skipped).

D1 steps to match: first logged step at which a run reaches the random start's mean final F1
   at that budget minus 0.01 ("not reached" counts as never). Median over runs.
D2 any-time F1 at steps 10, 30, 100 (or the last step if training is shorter).
D3 stability: SD of final macro-F1 across seeds. The written arm is first averaged over writes per
   seed (as in every other table); because averaging alone shrinks SD, the per-write SD (SD across
   seeds for each write, then the mean over writes) is reported too. Ratio written/random with a
   seed-bootstrap 95% CI on the per-write version.
D4 loss jitter: mean |delta training loss| over the second half of training.
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from warmdraft import data

ANYTIME = (10, 30, 100)
BUDGETS = ("16", "64", "256", "all")
P3_BUDGETS = ("16", "64", "256")
N_BOOT = 2000


def load(tags: list[str]) -> pd.DataFrame:
    files = [data.ROOT / "results" / f"{t}.csv" for t in tags]
    d = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    d["budget"] = d["budget"].astype(str)
    d["steps"] = d["trace_steps"].map(json.loads)
    d["f1s"] = d["trace_f1"].map(json.loads)
    d["panel"] = d["dataset"] + " / " + d["scheme"]
    return d


def first_reach(steps: list[int], f1s: list[float], target: float) -> float:
    return next((s for s, f in zip(steps, f1s) if f >= target), np.inf)


def at_step(steps: list[int], f1s: list[float], k: int) -> float:
    """F1 at step k, or at the last logged step if training is shorter."""
    return f1s[steps.index(k)] if k in steps else f1s[-1]


def sd_ratio_ci(g: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float]:
    """Per-write SD across seeds (written) / SD across seeds (random), with a seed-bootstrap 95% CI."""
    rnd = g[g.arm == "random"].set_index("seed")["macro_f1"]
    wr = g[g.arm == "written"].pivot_table(index="seed", columns="write", values="macro_f1")
    seeds = rnd.index.to_numpy()
    point = wr.std(ddof=1).mean() / rnd.std(ddof=1)
    boots = []
    for _ in range(N_BOOT):
        s = rng.choice(seeds, len(seeds))
        den = rnd.loc[s].std(ddof=1)
        if den > 0:
            boots.append(wr.loc[s].std(ddof=1).mean() / den)
    return float(point), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main(tags: list[str]) -> None:
    d = load(tags)
    rng = np.random.default_rng(0)
    rows = []
    for (panel, budget), g in d.groupby(["panel", "budget"], sort=False):
        if budget not in BUDGETS:
            continue
        rnd, wr = g[g.arm == "random"], g[g.arm == "written"]
        target = rnd["macro_f1"].mean() - 0.01
        reach = {arm: np.array([first_reach(s, f, target) for s, f in zip(x["steps"], x["f1s"])]) for arm, x in (("random", rnd), ("written", wr))}
        row = {"panel": panel, "budget": budget, "steps (total)": int(g["n_steps"].max()),
               "D1 median steps to match, random": float(np.median(reach["random"])),
               "D1 median steps to match, written": float(np.median(reach["written"])),
               "D1 reached, written %": 100 * float(np.isfinite(reach["written"]).mean())}
        for k in ANYTIME:
            fr = np.mean([at_step(s, f, k) for s, f in zip(rnd["steps"], rnd["f1s"])])
            fw = np.mean([at_step(s, f, k) for s, f in zip(wr["steps"], wr["f1s"])])
            row[f"D2 F1@{k} random"], row[f"D2 F1@{k} written"] = round(fr, 3), round(fw, 3)
        per_seed_w = wr.groupby("seed")["macro_f1"].mean()
        row["D3 SD random"] = round(float(rnd["macro_f1"].std(ddof=1)), 4)
        row["D3 SD written (write-avg)"] = round(float(per_seed_w.std(ddof=1)), 4)
        ratio, lo, hi = sd_ratio_ci(g, rng)
        row["D3 per-write SD ratio w/r"] = f"{ratio:.2f} [{lo:.2f}, {hi:.2f}]"
        row["_sd_ratio"], row["_sd_hi"] = ratio, hi
        row["D4 jitter random"] = round(float(rnd["loss_jitter"].mean()), 4)
        row["D4 jitter written"] = round(float(wr["loss_jitter"].mean()), 4)
        rows.append(row)
    t = pd.DataFrame(rows)

    # P3 verdict per panel: at budgets <= 256, fewer median steps to match AND lower per-write SD (CI below 1).
    p3 = []
    for panel, g in t[t.budget.isin(P3_BUDGETS)].groupby("panel", sort=False):
        faster = (g["D1 median steps to match, written"] < g["D1 median steps to match, random"]).all()
        steadier = (g["_sd_hi"] < 1).all()
        p3.append({"panel": panel, "faster at 16/64/256": faster, "steadier at 16/64/256 (CI < 1)": steadier,
                   "P3": "confirmed" if faster and steadier else "not confirmed"})
    p3 = pd.DataFrame(p3)

    def fmt(x: float) -> str:
        return "never" if not np.isfinite(x) else f"{x:.0f}"

    show = t.drop(columns=["_sd_ratio", "_sd_hi"]).copy()
    for c in ("D1 median steps to match, random", "D1 median steps to match, written"):
        show[c] = show[c].map(fmt)
    lines = ["# Training dynamics: written start vs random start", "",
             f"Rules: `docs/PREREG.md` (extension, D1–D4, P3). Source: `results/{{{','.join(tags)}}}.csv`. The frozen schedule is short "
             "(max(30 steps, 5 epochs)), so step counts are small; test-set trajectories are descriptive only.", "",
             "## Prediction P3", "", p3.to_markdown(index=False), "",
             "## D1 steps to match and D3 stability", "",
             show[["panel", "budget", "steps (total)", "D1 median steps to match, random", "D1 median steps to match, written",
                   "D1 reached, written %", "D3 SD random", "D3 SD written (write-avg)", "D3 per-write SD ratio w/r"]].to_markdown(index=False), "",
             "## D2 any-time macro-F1", "",
             show[["panel", "budget"] + [f"D2 F1@{k} {a}" for k in ANYTIME for a in ("random", "written")]].to_markdown(index=False), "",
             "## D4 loss jitter (mean |Δ loss|, second half of training)", "",
             show[["panel", "budget", "D4 jitter random", "D4 jitter written"]].to_markdown(index=False), ""]

    for budget in ("64", "all"):
        panels = list(dict.fromkeys(d["panel"]))
        cols = 4
        fig, axes = plt.subplots(int(np.ceil(len(panels) / cols)), cols, figsize=(4.2 * cols, 3.2 * np.ceil(len(panels) / cols)), squeeze=False)
        for ax, panel in zip(axes.flat, panels):
            g = d[(d.panel == panel) & (d.budget == budget)]
            for arm, colour in (("random", "C0"), ("written", "C3")):
                x = g[g.arm == arm]
                if x.empty:
                    continue
                steps = x["steps"].iloc[0]
                curves = np.array([f for s, f in zip(x["steps"], x["f1s"]) if s == steps])
                mean, sd = curves.mean(0), curves.std(0)
                ax.plot(steps, mean, color=colour, label=arm, marker="o", ms=2)
                ax.fill_between(steps, mean - sd, mean + sd, color=colour, alpha=0.15)
            ax.set_title(f"{panel} ({budget} labels)", fontsize=9)
            ax.set_xlabel("optimiser step")
            ax.set_ylabel("test macro-F1")
            ax.grid(alpha=0.3)
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=8)
        fig.tight_layout()
        out = data.ROOT / "reports" / "figures" / f"dynamics_{budget}.png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        lines += [f"![dynamics {budget}](figures/dynamics_{budget}.png)", ""]

    text = "\n".join(lines)
    (data.ROOT / "reports" / "dynamics.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:] or ["dynamics", "dynamics_ext"])
