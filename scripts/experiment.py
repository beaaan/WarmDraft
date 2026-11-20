"""Train the BoW MLP from every starting point and record test metrics.

Arms (all share the model, the frozen TrainConfig and the paired label samples):
  random       PyTorch default init
  written      LLM-written weights, then full training
  shuffled     written weights with vocabulary columns permuted within frequency bins
  sign_only    written weights replaced by sign x mean magnitude
  frozen_head  written first layer frozen, only the output layer trained
Budget 0 evaluates the starting point without training.

Usage:
  python scripts/experiment.py --tag pilot --datasets vi_sms --schemes official \
      --arms random written shuffled --budgets 16 64 256 --seeds 0 1 2 3 4
Results: results/<tag>.csv (one row per run).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from warmdraft import data, runner, writer
from warmdraft.budgets import BUDGETS, SEEDS
from warmdraft.metrics import evaluate
from warmdraft.model import predict_proba, random_init, train

WRITES = data.ROOT / "writes"
ARMS = ("random", "written", "shuffled", "sign_only", "frozen_head")
_CACHE: dict = {}


def write_files(name: str) -> list[Path]:
    """Accepted writes for a dataset: writes/<name>/<llm>_<k>.json with status 'ok'."""
    files = sorted(WRITES.glob(f"{name}/*_[0-9]*.json"))
    return [f for f in files if json.loads(f.read_text(encoding="utf-8")).get("status") == "ok"]


def _prep(name, scheme):
    key = (name, scheme)
    if key not in _CACHE:
        _CACHE[key] = runner.prepare(name, scheme)
    return _CACHE[key]


def _written(path: str, prep) -> writer.Written:
    key = ("w", path, prep.name, prep.scheme)
    if key not in _CACHE:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
        _CACHE[key] = writer.parse(rec["reply"], prep.vocab, data.SPECS[prep.name].label_names)
    return _CACHE[key]


def _job(args):
    name, scheme, arm, write, budget, seed, cfg = args
    prep = _prep(name, scheme)
    if arm == "random":
        model = random_init(len(prep.vocab), prep.n_classes, seed)
    else:
        w = _written(write, prep)
        if arm == "shuffled":
            w = writer.shuffled(w, prep.vocab, seed)
        elif arm == "sign_only":
            w = writer.sign_only(w)
        model = writer.build_model(w, seed)
    idx = runner.labelled(prep, budget, seed)
    if len(idx):
        train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed, freeze_hidden=arm == "frozen_head")
    m = evaluate(prep.y_test, predict_proba(model, prep.X_test))
    return {"dataset": name, "scheme": scheme, "arm": arm, "write": Path(write).stem if write else "",
            "budget": str(budget), "seed": seed, **m}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(data.EVAL_DATASETS))
    ap.add_argument("--schemes", nargs="+", default=None, help="vi_sms schemes; other datasets use 'official'")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--budgets", nargs="+", default=[str(b) for b in BUDGETS])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--writes", nargs="*", default=None, help="write stems to use (default: all accepted)")
    ap.add_argument("--train-mult", type=int, default=1,
                    help="multiply min_steps and epochs of the frozen config (longer-training check)")
    a = ap.parse_args()
    budgets = [b if b == "all" else int(b) for b in a.budgets]
    cfg = runner.frozen()["mlp"]
    if a.train_mult != 1:
        cfg = dataclasses.replace(cfg, min_steps=cfg.min_steps * a.train_mult, epochs=cfg.epochs * a.train_mult)
    print("train config:", cfg)

    jobs = []
    for name in a.datasets:
        schemes = (a.schemes or list(data.SCHEMES["vi_sms"])) if name == "vi_sms" else ["official"]
        files = [str(f) for f in write_files(name) if a.writes is None or f.stem in a.writes]
        if not files and any(arm != "random" for arm in a.arms):
            raise SystemExit(f"no accepted writes for {name}")
        for scheme in schemes:
            runner.prepare(name, scheme)
            for b in budgets:
                for s in a.seeds:
                    for arm in a.arms:
                        if arm == "random":
                            jobs.append((name, scheme, arm, "", b, s, cfg))
                        elif not (arm == "frozen_head" and b == 0):  # identical to written at budget 0
                            jobs += [(name, scheme, arm, f, b, s, cfg) for f in files]
    jobs.sort(key=lambda j: (j[0] != "ag_news", j[0] != "sst2", j[4] != "all"))
    print(f"{len(jobs)} runs on {runner.MAX_WORKERS} workers")
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = pool.map(_job, jobs, chunksize=2)
    out = data.ROOT / "results" / f"{a.tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
