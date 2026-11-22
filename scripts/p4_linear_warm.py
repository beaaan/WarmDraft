"""Tier-3 follow-up ablation (A1): Trainable 1-layer sparse linear warm start vs 2-layer BoW-MLP.

Tests Dr. Lindholm's Round-3 hypothesis: given that zero-label Written BoW behaves largely like
an additive weighted lexicon (T6), does the 2-layer ReLU BoW-MLP still outperform a trainable
1-layer linear classifier f(x) = Wx + b warm-started from the exact same LLM draft under
identical Adam fine-tuning (configs/frozen.json) at b in {0, 8, 16, 64, 256, all}?

Arms (exact paired seeds 0..9, exact same drafts & nested stratified label draws as main/main_ext):
  - mlp_written  : standard 2-layer ReLU BoW-MLP (writer.build_model)
  - lin_w2w1     : trainable 1-layer Linear(V, C) initialised at W0 = W2 @ W1, b0 = b2 + W2 @ ReLU(b1)
  - lin_t6       : trainable 1-layer Linear(V, C) initialised at T6 additive table W0[:,j]=f(e_j)-f(0), b0=f(0)
  - lin_random   : trainable 1-layer Linear(V, C) with PyTorch Kaiming init

Outputs: results/p4_linear_warm.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import stats
from torch import nn

from experiment import write_files
from warmdraft import data, runner, writer
from warmdraft.metrics import evaluate
from warmdraft.model import TrainConfig, predict_proba, train

BUDGETS = ("0", "8", "16", "64", "256", "all")
SEEDS = range(10)
PANELS = [(ds, "official") for ds in data.EVAL_DATASETS] + [("vi_sms", "heldout_batch")]
OUT = data.ROOT / "results" / "p4_linear_warm.csv"


class LinearBoW(nn.Module):
    """1-layer linear bag-of-words classifier compatible with warmdraft.model.train & predict_proba."""

    def __init__(self, vocab_size: int, n_classes: int):
        super().__init__()
        self.out = nn.Linear(vocab_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(x)


def init_lin_w2w1(w: writer.Written) -> LinearBoW:
    m = LinearBoW(w.W1.shape[1], w.W2.shape[0])
    W_eff = w.W2 @ w.W1
    b_eff = w.b2 + w.W2 @ np.maximum(w.b1, 0.0)
    with torch.no_grad():
        m.out.weight.copy_(torch.from_numpy(W_eff.astype(np.float32)))
        m.out.bias.copy_(torch.from_numpy(b_eff.astype(np.float32)))
    return m


def init_lin_t6(w: writer.Written, seed: int) -> LinearBoW:
    mlp = writer.build_model(w, seed)
    mlp.eval()
    V = w.W1.shape[1]
    C = w.W2.shape[0]
    with torch.no_grad():
        f0 = mlp(torch.zeros((1, V), dtype=torch.float32))[0]
        fe = mlp(torch.eye(V, dtype=torch.float32))
        W_t6 = (fe - f0.unsqueeze(0)).T  # (C, V)
    m = LinearBoW(V, C)
    with torch.no_grad():
        m.out.weight.copy_(W_t6)
        m.out.bias.copy_(f0)
    return m


def init_lin_random(vocab_size: int, n_classes: int, seed: int) -> LinearBoW:
    torch.manual_seed(seed)
    return LinearBoW(vocab_size, n_classes)


def run_panel(dataset: str, scheme: str, cfg: TrainConfig) -> list[dict]:
    prep = runner.prepare(dataset, scheme)
    writes = write_files(dataset)
    parsed = [
        writer.parse(json.loads(wf.read_text(encoding="utf-8"))["reply"], prep.vocab, data.SPECS[dataset].label_names)
        for wf in writes
    ]
    V, C = len(prep.vocab), prep.n_classes
    rows: list[dict] = []
    for s in SEEDS:
        w_idx = s % len(parsed)
        w = parsed[w_idx]
        w_stem = writes[w_idx].stem
        for b_str in BUDGETS:
            if b_str == "0":
                X_tr, y_tr = prep.X_train[:0], prep.y_train[:0]
            elif b_str == "all":
                X_tr, y_tr = prep.X_train, prep.y_train
            else:
                idx = runner.labelled(prep, int(b_str), s)
                X_tr, y_tr = prep.X_train[idx], prep.y_train[idx]

            arms = {
                "mlp_written": writer.build_model(w, s),
                "lin_w2w1": init_lin_w2w1(w),
                "lin_t6": init_lin_t6(w, s),
                "lin_random": init_lin_random(V, C, s),
            }
            for arm_name, model in arms.items():
                if b_str != "0":
                    train(model, X_tr, y_tr, cfg, s)
                proba = predict_proba(model, prep.X_test)
                m = evaluate(prep.y_test, proba)
                rows.append({
                    "dataset": dataset,
                    "scheme": scheme,
                    "budget": b_str,
                    "seed": s,
                    "write": w_stem,
                    "arm": arm_name,
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                    "pr_auc": m.get("pr_auc", float("nan")),
                })
    return rows


def summarize(df: pd.DataFrame) -> None:
    print("\n=== PAIRED SUMMARY: mlp_written vs lin_w2w1 & lin_t6 (10 seeds, df=9) ===")
    for b_str in ("0", "8", "64", "256", "all"):
        print(f"\n--- Budget b = {b_str} ---")
        sub = df[df["budget"] == b_str]
        w_wins_w2w1 = 0
        w_losses_w2w1 = 0
        w_wins_t6 = 0
        w_losses_t6 = 0
        for ds, sch in PANELS:
            p = sub[(sub["dataset"] == ds) & (sub["scheme"] == sch)]
            piv = p.pivot(index="seed", columns="arm", values="macro_f1")
            d1 = piv["mlp_written"] - piv["lin_w2w1"]
            d2 = piv["mlp_written"] - piv["lin_t6"]
            ci1 = stats.t.ppf(0.975, df=len(d1) - 1) * d1.std(ddof=1) / np.sqrt(len(d1))
            ci2 = stats.t.ppf(0.975, df=len(d2) - 1) * d2.std(ddof=1) / np.sqrt(len(d2))
            s1 = "+" if (d1.mean() - ci1 > 0) else ("-" if (d1.mean() + ci1 < 0) else " ")
            s2 = "+" if (d2.mean() - ci2 > 0) else ("-" if (d2.mean() + ci2 < 0) else " ")
            if sch == "official":
                w_wins_w2w1 += (s1 == "+")
                w_losses_w2w1 += (s1 == "-")
                w_wins_t6 += (s2 == "+")
                w_losses_t6 += (s2 == "-")
            lbl = f"{ds}/{sch[:4]}"
            print(
                f"  {lbl:16s} MLP={piv['mlp_written'].mean():.3f} "
                f"W2W1={piv['lin_w2w1'].mean():.3f} ({d1.mean():+.4f}{s1}) "
                f"T6={piv['lin_t6'].mean():.3f} ({d2.mean():+.4f}{s2}) "
                f"LinRnd={piv['lin_random'].mean():.3f}"
            )
        print(
            f"  [Official 9 sets] MLP vs W2W1: {w_wins_w2w1}W / {w_losses_w2w1}L | "
            f"MLP vs T6: {w_wins_t6}W / {w_losses_t6}L"
        )


def main() -> None:
    runner.single_thread()
    cfg = runner.frozen()["mlp"]
    t0 = time.time()
    all_rows: list[dict] = []
    for ds, sch in PANELS:
        ts = time.time()
        rows = run_panel(ds, sch, cfg)
        all_rows.extend(rows)
        print(f"[A1-Linear] {ds}/{sch}: {len(rows)} runs in {time.time() - ts:.1f}s", flush=True)
    df = pd.DataFrame(all_rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows to {OUT} in {time.time() - t0:.1f}s")
    summarize(df)


if __name__ == "__main__":
    main()
