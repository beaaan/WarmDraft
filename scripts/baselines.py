"""Gate check for Nov 22: random-start MLP, TF-IDF+LR and TF-IDF+NB on every evaluation split.

Uses the frozen hyperparameters from configs/frozen.json. Budgets 0..all x seeds 0-9 with
nested paired samples. LR and NB are deterministic, so at budget "all" (identical data for
every seed) they run once. Writes results/<tag>.csv and reports/<tag>.md.

Usage:
  python scripts/baselines.py                                  # the original six panels
  python scripts/baselines.py --tag baselines_ext --models tfidf_lr tfidf_nb \
      --datasets banking77 dbpedia14 vihsd vsfc_topic vsmec --budgets 8 16 32 64 128 256 512 all
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool

import pandas as pd

from warmdraft import data, runner
from warmdraft.budgets import BUDGETS, SEEDS

ORIGINAL = [("vi_sms", s) for s in data.SCHEMES["vi_sms"]] + [(n, "official") for n in ("vi_ocd", "sst2", "ag_news")]
MODELS = ("mlp_random", "tfidf_lr", "tfidf_nb")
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


def main(targets, models, budgets, seeds, tag) -> None:
    frozen = runner.frozen()
    for t in targets:
        runner.prepare(*t)
    jobs = []
    for name, scheme in targets:
        for b in budgets:
            for s in seeds:
                for m in models:
                    if m == "mlp_random" or (b != 0 and (b != "all" or s == seeds[0])):
                        jobs.append((name, scheme, m, b, s, frozen))
    # Large datasets and "all" budgets first so the slowest jobs don't finish last.
    jobs.sort(key=lambda j: (j[0] not in ("dbpedia14", "ag_news", "sst2"), j[3] != "all"))
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = pool.map(_job, jobs, chunksize=1)

    df = pd.DataFrame(rows)
    out_csv = data.ROOT / "results" / f"{tag}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    agg = df.groupby(["dataset", "scheme", "model", "budget"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    agg["cell"] = agg.apply(lambda r: f"{r['mean']:.3f}" + (f" ± {r['std']:.3f}" if r["count"] > 1 else ""), axis=1)
    lines = [f"# Baselines: test macro-F1 (mean ± std over seeds {seeds[0]}-{seeds[-1]})", "",
             "Frozen hyperparameters from `configs/frozen.json` (tuned on en_sms only). LR/NB at `all` run once (deterministic).", ""]
    for (name, scheme), g in agg.groupby(["dataset", "scheme"], sort=False):
        cols = sorted(set(g.budget), key=lambda b: (b == "all", int(b) if b != "all" else 0))
        table = g.pivot(index="model", columns="budget", values="cell").reindex(columns=cols)
        lines += [f"## {name} / {scheme}", "", table.fillna("—").to_markdown(), ""]
    (data.ROOT / "reports" / f"{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baselines")
    ap.add_argument("--datasets", nargs="*", default=None, help="default: the original six panels")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--budgets", nargs="+", default=[str(b) for b in BUDGETS])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    a = ap.parse_args()
    if a.datasets:
        targets = [(n, s) for n in a.datasets for s in (data.SCHEMES.get(n, ("official",)))]
    else:
        targets = ORIGINAL
    main(targets, a.models, [b if b == "all" else int(b) for b in a.budgets], a.seeds, a.tag)
