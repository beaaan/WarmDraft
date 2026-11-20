"""Tune hyperparameters once on English UCI SMS Spam (train/dev), then freeze them.

Random-start MLP, logistic regression and naive Bayes are each tuned on the dev split.
Selection score: mean dev macro-F1 over budgets {16, 64, 256, all} x seeds 0-4, so the
settings are chosen for the whole label range, not one budget. Ties go to the cheaper
config (fewer steps, lower lr). Grids are centred on the round-1 winners, which all sat on
a grid edge. Writes reports/tuning/en_sms_grid.csv and configs/frozen.json.
"""

from __future__ import annotations

import itertools
import json
from multiprocessing import Pool

import pandas as pd

from warmdraft import data, runner
from warmdraft.model import TrainConfig

BUDGETS = (16, 64, 256, "all")
SEEDS = range(5)
MLP_GRID = [TrainConfig(lr=lr, weight_decay=wd, min_steps=s)
            for lr, wd, s in itertools.product((3e-4, 1e-3, 3e-3), (0.0, 1e-4, 1e-3), (30, 100, 300))]
LR_GRID = [{"C": C, "class_weight": cw} for C in (1.0, 10.0, 100.0, 1000.0, 10000.0) for cw in (None, "balanced")]
NB_GRID = (0.001, 0.003, 0.01, 0.03, 0.1)


def _job(args):
    kind, param, budget, seed = args
    prep = runner.prepare("en_sms", "tune")
    if kind == "mlp":
        m = runner.run_mlp_random(prep, budget, seed, TrainConfig(**param))
    elif kind == "lr":
        m = runner.run_lr(prep, budget, seed, param)
    else:
        m = runner.run_nb(prep, budget, seed, param)
    return {"model": kind, "param": json.dumps(param), "budget": str(budget), "seed": seed, **m}


def main() -> None:
    runner.prepare("en_sms", "tune")  # build the cache once before workers start
    jobs = [("mlp", c.as_dict(), b, s) for c in MLP_GRID for b in BUDGETS for s in SEEDS]
    jobs += [("lr", C, b, s) for C in LR_GRID for b in BUDGETS for s in SEEDS]
    jobs += [("nb", a, b, s) for a in NB_GRID for b in BUDGETS for s in SEEDS]
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    df = pd.DataFrame(rows)
    out = data.ROOT / "reports" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "en_sms_grid.csv", index=False)

    score = df.groupby(["model", "param"])["macro_f1"].mean().reset_index()
    best: dict[str, tuple[str, float]] = {}
    for kind in ("mlp", "lr", "nb"):
        cands = []
        for param, f1 in score.loc[score.model == kind, ["param", "macro_f1"]].itertuples(index=False):
            p = json.loads(param)
            if kind == "mlp":
                cost = (p["min_steps"], p["lr"], p["weight_decay"])
            elif kind == "lr":
                cost = (p["C"], p["class_weight"] or "")
            else:
                cost = (p,)
            cands.append((-round(f1, 4), cost, param, f1))
        cands.sort()
        best[kind] = (cands[0][2], cands[0][3])
        print(f"{kind}: best {best[kind][0]}  mean dev macro-F1 {best[kind][1]:.4f}")
        for c in cands[:5]:
            print(f"   {c[3]:.4f}  {c[2]}")

    frozen = {"mlp": json.loads(best["mlp"][0]), "lr": json.loads(best["lr"][0]), "nb_alpha": json.loads(best["nb"][0]),
              "selection": "mean dev macro-F1 over budgets 16/64/256/all x seeds 0-4 on en_sms/tune",
              "scores": {k: round(v[1], 4) for k, v in best.items()}}
    runner.FROZEN.parent.mkdir(parents=True, exist_ok=True)
    runner.FROZEN.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    print("frozen ->", runner.FROZEN)


if __name__ == "__main__":
    main()
