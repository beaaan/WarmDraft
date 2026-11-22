"""Train the BoW MLP from every starting point and record test metrics.

Arms (all share the model, the frozen TrainConfig and the paired label samples):
  random          PyTorch default init
  written         LLM-written weights, then full training
  shuffled        written weights with vocabulary columns permuted within frequency bins
  sign_only       written weights replaced by sign x mean magnitude
  frozen_head     written first layer frozen, only the output layer trained
  name_init       control: a start built only from the class-name words (writer.name_init), no LLM
  support_only    written start; first-layer entries the LLM left unwritten stay at their starting values
  pseudo          random init; trained on the LLM-labelled 500-text pool plus the human labels
                  (human label wins on overlap); one run per labelling LLM
  written_pseudo  written init + the same pool, labelled by the write's own LLM
  select          rule S (docs/PREREG.md): 4-fold CV on the first 16 human labels picks written
                  or random init, then trains on all `budget` labels; budgets >= 16 only
Budget 0 evaluates the starting point without training (pseudo arms: pool only).

--trace logs training dynamics (docs/PREREG.md, extension): test macro-F1 at checkpoint steps
(`trace_steps`, `trace_f1`), `n_steps`, `final_loss` and `loss_jitter`. The trajectory never
stops training or selects a model. --lr-mult and --class-weight change the training config
(PREREG part 3); --save-proba DIR saves each run's test probabilities as .npz.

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

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from warmdraft import data, runner, writer
from warmdraft.budgets import BUDGETS, SEEDS
from warmdraft.metrics import evaluate
from warmdraft.model import Trace, hidden_for, predict_proba, random_init, train

WRITES = data.ROOT / "writes"
LLM = data.ROOT / "llm"
ARMS = ("random", "written", "shuffled", "sign_only", "frozen_head", "pseudo", "written_pseudo", "select",
        "name_init", "support_only")
NO_WRITE = ("random", "name_init")  # arms that do not use an LLM write
LABELERS = ("opus", "astra")
SELECT_N = 16
_CACHE: dict = {}


def pool_labels(name: str, llm: str) -> dict[str, int]:
    """LLM labels of the 500-text pool: {row id: class index}, from llm/<name>/label_*_<llm>.json."""
    out: dict[str, int] = {}
    for f in sorted(LLM.glob(f"{name}/label_*_{llm}.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec["status"] != "ok":
            raise SystemExit(f"{f} is {rec['status']}: {rec.get('reason')}")
        out.update(rec["labels"])
    if not out:
        raise SystemExit(f"no LLM pool labels for {name}/{llm}")
    return out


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


def _pool(prep, llm: str) -> tuple[np.ndarray, np.ndarray]:
    """Train-row indices and LLM labels of the pool, in this split's row order."""
    key = ("p", prep.name, prep.scheme, llm)
    if key not in _CACHE:
        labels = pool_labels(prep.name, llm)
        pos = {i: k for k, i in enumerate(prep.ids_train)}
        rows = np.array([pos[i] for i in labels], dtype=np.int64)
        _CACHE[key] = (rows, np.array(list(labels.values()), dtype=np.int64))
    return _CACHE[key]


def _init(prep, write: str, seed: int, arm: str):
    if arm == "name_init":
        names = data.SPECS[prep.name].label_names
        return writer.build_model(writer.name_init(names, prep.vocab, hidden_for(prep.n_classes)), seed)
    if not write:
        return random_init(len(prep.vocab), prep.n_classes, seed)
    w = _written(write, prep)
    if arm == "shuffled":
        w = writer.shuffled(w, prep.vocab, seed)
    elif arm == "sign_only":
        w = writer.sign_only(w)
    return writer.build_model(w, seed)


def _select_written(prep, write: str, idx: np.ndarray, seed: int, cfg) -> bool:
    """Rule S: on the first SELECT_N labelled rows, stratified CV; True if the written start wins.

    Limitation (logged in docs/PREREG.md after review): when the rarest class in the first 16
    stratified labels has < 2 examples (true on 100% of seeds for all five extension datasets),
    `k < 2` silently returns False (random) without running CV. Kept as-is so dense_ext.csv
    remains reproducible; Rule S conclusions apply only to the six original panels.
    """
    first = idx[:SELECT_N]
    y = prep.y_train[first]
    k = min(4, int(np.bincount(y).min()))
    if k < 2:
        return False
    scores = {False: [], True: []}
    for tr, va in StratifiedKFold(k, shuffle=True, random_state=seed).split(first, y):
        for use_written in (False, True):
            model = _init(prep, write if use_written else "", seed, "written")
            train(model, prep.X_train[first[tr]], y[tr], cfg, seed)
            pred = predict_proba(model, prep.X_train[first[va]]).argmax(1)
            scores[use_written].append(f1_score(y[va], pred, average="macro", zero_division=0))
    return float(np.mean(scores[True])) > float(np.mean(scores[False]))


def _jitter(losses: list[float]) -> float:
    """D4: mean |delta loss| between consecutive steps over the second half of training."""
    half = np.asarray(losses[len(losses) // 2 :])
    return float(np.abs(np.diff(half)).mean()) if len(half) > 1 else float("nan")


def _job(args):
    name, scheme, arm, write, budget, seed, cfg, traced, save = args
    prep = _prep(name, scheme)
    idx = runner.labelled(prep, budget, seed)
    chosen = ""
    trace = Trace(lambda m: f1_score(prep.y_test, predict_proba(m, prep.X_test).argmax(1), average="macro",
                                     zero_division=0)) if traced else None
    if arm in ("pseudo", "written_pseudo"):
        llm = write if arm == "pseudo" else Path(write).stem.split("_")[0]
        model = _init(prep, "" if arm == "pseudo" else write, seed, arm)
        rows, ylab = _pool(prep, llm)
        keep = ~np.isin(rows, idx)  # human label wins where both exist
        X = sp.vstack([prep.X_train[idx], prep.X_train[rows[keep]]]).tocsr()
        y = np.concatenate([prep.y_train[idx], ylab[keep]])
        train(model, X, y, cfg, seed, trace=trace)
    else:
        if arm == "select":
            use = _select_written(prep, write, idx, seed, cfg)
            chosen = "written" if use else "random"
            model = _init(prep, write if use else "", seed, "written")
        else:
            model = _init(prep, "" if arm == "random" else write, seed, arm)
        mask = torch.from_numpy(_written(write, prep).W1 == 0) if arm == "support_only" else None
        if len(idx):
            train(model, prep.X_train[idx], prep.y_train[idx], cfg, seed, freeze_hidden=arm == "frozen_head", trace=trace,
                  fixed_mask=mask)
    proba = predict_proba(model, prep.X_test)
    m = evaluate(prep.y_test, proba)
    if save:
        stem = Path(write).stem if write and arm != "pseudo" else write or "none"
        np.savez_compressed(Path(save) / f"{name}__{scheme}__{arm}__{stem}__{budget}__{seed}.npz",
                            proba=proba.astype(np.float16))
    label = write if arm == "pseudo" else (Path(write).stem if write else "")
    row = {"dataset": name, "scheme": scheme, "arm": arm, "write": label, "chosen": chosen,
           "budget": str(budget), "seed": seed, **m}
    if trace is not None:
        row.update(n_steps=len(trace.losses), loss_jitter=_jitter(trace.losses),
                   final_loss=trace.losses[-1] if trace.losses else float("nan"),
                   trace_steps=json.dumps(trace.steps), trace_f1=json.dumps([round(s, 5) for s in trace.scores]))
    return row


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
    ap.add_argument("--trace", action="store_true", help="log training dynamics (slower: evaluates at checkpoints)")
    ap.add_argument("--lr-mult", type=float, default=1.0, help="multiply the frozen learning rate")
    ap.add_argument("--class-weight", action="store_true", help="balanced class weights in the loss")
    ap.add_argument("--save-proba", default="", help="directory for per-run test probabilities (.npz)")
    a = ap.parse_args()
    budgets = [b if b == "all" else int(b) for b in a.budgets]
    cfg = runner.frozen()["mlp"]
    if a.train_mult != 1:
        cfg = dataclasses.replace(cfg, min_steps=cfg.min_steps * a.train_mult, epochs=cfg.epochs * a.train_mult)
    if a.lr_mult != 1:
        cfg = dataclasses.replace(cfg, lr=cfg.lr * a.lr_mult)
    if a.class_weight:
        cfg = dataclasses.replace(cfg, class_weight=True)
    if a.save_proba:
        Path(a.save_proba).mkdir(parents=True, exist_ok=True)
    print("train config:", cfg)

    jobs = []
    for name in a.datasets:
        schemes = (a.schemes or list(data.SCHEMES["vi_sms"])) if name == "vi_sms" else ["official"]
        files = [str(f) for f in write_files(name) if a.writes is None or f.stem in a.writes]
        if not files and any(arm not in NO_WRITE for arm in a.arms):
            raise SystemExit(f"no accepted writes for {name}")
        for scheme in schemes:
            runner.prepare(name, scheme)
            for b in budgets:
                for s in a.seeds:
                    for arm in a.arms:
                        job = (name, scheme, arm)
                        tail = (b, s, cfg, a.trace, a.save_proba)
                        if arm in NO_WRITE:
                            jobs.append((*job, "", *tail))
                        elif arm == "pseudo":
                            jobs += [(*job, llm, *tail) for llm in LABELERS]
                        elif arm == "frozen_head" and b == 0:  # identical to written at budget 0
                            continue
                        elif arm == "select" and (b == "all" or b < SELECT_N):
                            continue  # rule S needs 16 labels; at "all" there is nothing to save
                        else:
                            jobs += [(*job, f, *tail) for f in files]
    big = {"dbpedia14", "ag_news", "sst2"}  # long "all" runs first, so workers finish together
    jobs.sort(key=lambda j: (j[0] not in big, j[4] != "all"))
    print(f"{len(jobs)} runs on {runner.MAX_WORKERS} workers")
    with Pool(runner.MAX_WORKERS, initializer=runner.single_thread) as pool:
        rows = pool.map(_job, jobs, chunksize=2)
    out = data.ROOT / "results" / f"{a.tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
