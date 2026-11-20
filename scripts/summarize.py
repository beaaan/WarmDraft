"""Summarise results/<tag>.csv into reports/<tag>.md.

Per (dataset, scheme): mean ± std macro-F1 per arm and budget (written arms averaged over
writes first, then over seeds), and the paired difference of each arm against `random`
on the same seed, with a 95% bootstrap CI over seeds.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from warmdraft import data

ORDER = ["0", "8", "16", "32", "64", "128", "256", "512", "all"]


def boot_ci(x: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarise(df: pd.DataFrame, metric: str = "macro_f1") -> str:
    df = df.copy()
    df["budget"] = df["budget"].astype(str)
    # Average over writes so every (arm, budget, seed) is one number.
    per_seed = df.groupby(["dataset", "scheme", "arm", "budget", "seed"])[metric].mean().reset_index()
    lines = []
    for (name, scheme), g in per_seed.groupby(["dataset", "scheme"], sort=False):
        budgets = [b for b in ORDER if b in set(g.budget)]
        agg = g.groupby(["arm", "budget"])[metric].agg(["mean", "std"]).reset_index()
        agg["cell"] = agg.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
        table = agg.pivot(index="arm", columns="budget", values="cell").reindex(columns=budgets)
        lines += [f"## {name} / {scheme}: test {metric} (mean ± std over seeds)", "", table.fillna("—").to_markdown(), ""]
        if "random" in set(g.arm):
            base = g[g.arm == "random"].set_index(["budget", "seed"])[metric]
            rows = []
            for arm in sorted(set(g.arm) - {"random"}):
                cur = g[g.arm == arm].set_index(["budget", "seed"])[metric]
                for b in budgets:
                    if b == "0":
                        continue
                    d = (cur.xs(b, level="budget") - base.xs(b, level="budget")).dropna().to_numpy()
                    if len(d):
                        lo, hi = boot_ci(d)
                        rows.append({"arm": arm, "budget": b, "cell": f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"})
            if rows:
                diff = pd.DataFrame(rows).pivot(index="arm", columns="budget", values="cell")
                diff = diff.reindex(columns=[b for b in budgets if b in diff.columns])
                lines += [f"Paired difference vs random (same seed), mean [95% bootstrap CI]:", "", diff.fillna("—").to_markdown(), ""]
    return "\n".join(lines)


def main(tag: str) -> None:
    df = pd.read_csv(data.ROOT / "results" / f"{tag}.csv")
    text = f"# Results: {tag}\n\nRows: {len(df)}. Written arms are averaged over writes before seeds.\n\n" + summarise(df)
    out = data.ROOT / "reports" / f"{tag}.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
