"""Gate check for Nov 22: random-start MLP, TF-IDF+LR and TF-IDF+NB on every evaluation split.

Uses the frozen hyperparameters from configs/frozen.json. Budgets 0..all x seeds 0-9 with
nested paired samples. LR and NB are deterministic, so at budget "all" (identical data for
every seed) they run once. Writes results/baselines.csv and reports/baselines.md.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool

import pandas as pd

from warmdraft import data, runner
from warmdraft.budgets import BUDGETS, SEEDS

TARGETS = [("vi_sms", s) for s in data.SCHEMES["vi_sms"]] + [(n, "official") for n in ("vi_ocd", "sst2", "ag_news")]
_PREP: dict = {}


def _prep(name, scheme):
    if (name, scheme) not in _PREP:
        _PREP[(name, scheme)] = runner.prepare(name, scheme)
    return _PREP[(name, scheme)]


def _job(args):
    name, scheme, model, budget, seed, frozen = args
    prep = _prep(name, scheme)
    if model == "mlp_random":
        m = runner.run_mlp_random(prep, budget, seed, frozen["mlp"])
    elif model == "tfidf_lr":
        m = runner.run_lr(prep, budget, seed, frozen["lr"])
    else:
        m = runner.run_nb(prep, budget, seed, frozen["nb_alpha"])
    return {"dataset": name, "scheme": scheme, "model": model, "budget": str(budget), "seed": seed, **m}


def main(targets) -> None:
    frozen = runner.frozen()
    for t in targets:
        runner.prepare(*t)
    jobs = []
    for name, scheme in targets:
        for b in BUDGETS:
            for s in SEEDS:
                jobs.append((name, scheme, "mlp_random", b, s, frozen))
                if b != 0 and (b != "all" or s == 0):
                    jobs += [(name, scheme, m, b, s, frozen) for m in ("tfidf_lr", "tfidf_nb")]
    # Large datasets first so the slowest jobs don't finish last.
    jobs.sort(key=lambda j: (j[0] != "ag_news", j[0] != "sst2", j[3] != "all"))
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = pool.map(_job, jobs, chunksize=1)

    df = pd.DataFrame(rows)
    out_csv = data.ROOT / "results" / "baselines.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    order = [str(b) for b in BUDGETS]
    agg = df.groupby(["dataset", "scheme", "model", "budget"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    agg["cell"] = agg.apply(lambda r: f"{r['mean']:.3f}" + (f" ± {r['std']:.3f}" if r["count"] > 1 else ""), axis=1)
    lines = ["# Baselines: test macro-F1 (mean ± std over seeds 0-9)", "",
             "Frozen hyperparameters from `configs/frozen.json` (tuned on en_sms only). LR/NB at `all` run once (deterministic).", ""]
    for (name, scheme), g in agg.groupby(["dataset", "scheme"], sort=False):
        table = g.pivot(index="model", columns="budget", values="cell").reindex(columns=[b for b in order if b in set(g.budget)])
        lines += [f"## {name} / {scheme}", "", table.fillna("—").to_markdown(), ""]
    (data.ROOT / "reports" / "baselines.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sel = sys.argv[1:]
    main([t for t in TARGETS if not sel or t[0] in sel])
