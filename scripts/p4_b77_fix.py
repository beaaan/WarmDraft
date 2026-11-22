"""PREREG part 4, T11-B77: Diagnosing and fixing 77-class distillation collapse on Banking77.

Tests two concrete hypotheses for Banking77's T11 collapse (W@0=0.596, D@0=0.174, D@16=0.062):
  1. Stage-1 under-optimisation: 1,000 steps, head LR 1e-3, backbone LR 3e-5, temperature T=2.0 -> D_b77@0
  2. Stage-2 catastrophic forgetting of unseen classes: fine-tuning with unlabelled KL-anchor replay
     (loss = CE_lab + 1.0 * T^2 * CE(z_unlab/T, p_T(W0))) -> D_b77_kl vs plain fine-tuning D_b77_plain.

Resumes per seed (0..5); outputs results/p4_b77_fix.csv and runs/proba/p4_b77_fix/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from encoders import BUDGETS, DEVICE, MAX_LEN, MODELS, WARMUP, WEIGHT_DECAY, _encode, _predict, finetune
from experiment import write_files
from hybrid import SEEDS, _logits
from warmdraft import data, runner, writer
from warmdraft.metrics import evaluate

NAME = "banking77"
POOL = 4000
DISTIL_STEPS = 1000
TEMP = 2.0
BACKBONE_LR = 3e-5
HEAD_LR = 1e-3
KL_ALPHA = 1.0
BATCH = 16

OUT = data.ROOT / "results" / "p4_b77_fix.csv"
PROBA = data.ROOT / "runs" / "proba" / "p4_b77_fix"


def _split_params(model):
    head_ids = {id(p) for n, p in model.named_parameters() if "classifier" in n}
    head = [p for p in model.parameters() if id(p) in head_ids]
    back = [p for p in model.parameters() if id(p) not in head_ids]
    return [
        {"params": back, "lr": BACKBONE_LR, "weight_decay": WEIGHT_DECAY},
        {"params": head, "lr": HEAD_LR, "weight_decay": WEIGHT_DECAY},
    ]


def distill_b77(model, enc: dict[str, torch.Tensor], teacher_logits: torch.Tensor, seed: int) -> int:
    """1,000-step temperature-scaled distillation with elevated classifier head LR."""
    n = len(teacher_logits)
    soft_t = torch.softmax(teacher_logits / TEMP, dim=1)
    opt = torch.optim.AdamW(_split_params(model))
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * DISTIL_STEPS), DISTIL_STEPS)
    scaler = torch.amp.GradScaler(DEVICE)
    gen = torch.Generator().manual_seed(seed)
    model.train()
    step, order, pos = 0, torch.randperm(n, generator=gen), 0
    while step < DISTIL_STEPS:
        if pos >= n:
            order, pos = torch.randperm(n, generator=gen), 0
        b = order[pos : pos + BATCH]
        pos += BATCH
        batch = {k: v[b].to(DEVICE) for k, v in enc.items()}
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits = model(**batch).logits.float()
        loss = (TEMP * TEMP) * torch.nn.functional.cross_entropy(logits / TEMP, soft_t[b].to(DEVICE))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
    return DISTIL_STEPS


def finetune_kl_replay(
    model,
    enc_lab: dict[str, torch.Tensor],
    y_lab: torch.Tensor,
    enc_pool: dict[str, torch.Tensor],
    teacher_pool_logits: torch.Tensor,
    seed: int,
) -> int:
    """T9 fine-tuning step count + unlabelled KL-anchor replay to prevent unseen-class forgetting."""
    n_lab = len(y_lab)
    n_pool = len(teacher_pool_logits)
    soft_t = torch.softmax(teacher_pool_logits / TEMP, dim=1)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=WEIGHT_DECAY)
    steps = max(20 * math.ceil(n_lab / BATCH), 200)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE)
    gen_l = torch.Generator().manual_seed(seed)
    gen_u = torch.Generator().manual_seed(seed + 1000)
    model.train()
    step = 0
    ord_l, pos_l = torch.randperm(n_lab, generator=gen_l), 0
    ord_u, pos_u = torch.randperm(n_pool, generator=gen_u), 0
    while step < steps:
        if pos_l >= n_lab:
            ord_l, pos_l = torch.randperm(n_lab, generator=gen_l), 0
        if pos_u >= n_pool:
            ord_u, pos_u = torch.randperm(n_pool, generator=gen_u), 0
        bl = ord_l[pos_l : pos_l + BATCH]
        bu = ord_u[pos_u : pos_u + BATCH]
        pos_l += BATCH
        pos_u += BATCH
        batch_l = {k: v[bl].to(DEVICE) for k, v in enc_lab.items()}
        batch_u = {k: v[bu].to(DEVICE) for k, v in enc_pool.items()}
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits_l = model(**batch_l).logits.float()
            logits_u = model(**batch_u).logits.float()
        loss_l = torch.nn.functional.cross_entropy(logits_l, y_lab[bl].to(DEVICE))
        loss_u = (TEMP * TEMP) * torch.nn.functional.cross_entropy(logits_u / TEMP, soft_t[bu].to(DEVICE))
        loss = loss_l + KL_ALPHA * loss_u
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
    return steps


def main() -> None:
    runner.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=data.ROOT)
    a = ap.parse_args()
    out = a.out_dir / "results" / "p4_b77_fix.csv"
    proba_dir = a.out_dir / "runs" / "proba" / "p4_b77_fix"
    out.parent.mkdir(parents=True, exist_ok=True)
    proba_dir.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["seed"])
    have = set(done["seed"].astype(int)) if len(done) else set()
    todo = [s for s in SEEDS if s not in have]
    if not todo:
        print("[T11-B77] All seeds 0..5 already done.")
        return

    model_id = MODELS["en"]
    writes = write_files(NAME)
    split, prep = data.load(NAME, "official"), runner.prepare(NAME)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    train_text = split.train["text"].tolist()
    test_enc = _encode(tok, split.test["text"].tolist())

    for s in todo:
        t0 = time.time()
        write = writes[s]
        rec = json.loads(write.read_text(encoding="utf-8"))
        w = writer.parse(rec["reply"], prep.vocab, data.SPECS[NAME].label_names)
        teacher = writer.build_model(w, s)
        n = prep.X_train.shape[0]
        pool = np.random.default_rng(s).choice(n, min(POOL, n), replace=False)
        pool_logits = _logits(teacher, prep.X_train[pool])
        pool_enc = _encode(tok, [train_text[i] for i in pool])

        proba = {"W0": torch.softmax(_logits(teacher, prep.X_test), dim=1).numpy()}
        steps = {"W0": 0}

        torch.manual_seed(s)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=prep.n_classes, local_files_only=True
        ).to(DEVICE)
        steps["D_b77_0"] = distill_b77(model, pool_enc, pool_logits, s)
        proba["D_b77_0"] = _predict(model, test_enc, batch=256)
        state = {k: v.cpu() for k, v in model.state_dict().items()}

        for b in BUDGETS:
            idx = runner.labelled(prep, b, s)
            enc_l = _encode(tok, [train_text[i] for i in idx])
            y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))

            # Stage 2a: plain fine-tuning
            model.load_state_dict(state)
            st_p = finetune(model, enc_l, y_l, s)
            proba[f"D_b77_plain_{b}"] = _predict(model, test_enc, batch=256)
            steps[f"D_b77_plain_{b}"] = DISTIL_STEPS + st_p

            # Stage 2b: KL-anchor replay fine-tuning
            model.load_state_dict(state)
            st_k = finetune_kl_replay(model, enc_l, y_l, pool_enc, pool_logits, s)
            proba[f"D_b77_kl_{b}"] = _predict(model, test_enc, batch=256)
            steps[f"D_b77_kl_{b}"] = DISTIL_STEPS + st_k

        del model
        torch.cuda.empty_cache()

        rows = []
        for key, p in proba.items():
            m = evaluate(prep.y_test, p)
            if key == "W0":
                arm, budget = "W0", "0"
            elif key == "D_b77_0":
                arm, budget = "D_b77", "0"
            else:
                parts = key.rsplit("_", 1)
                arm, budget = parts[0], parts[1]
            rows.append({
                "dataset": NAME,
                "budget": budget,
                "seed": s,
                "write": write.stem,
                "arm": arm,
                "steps": steps[key],
                "macro_f1": m["macro_f1"],
                "accuracy": m["accuracy"],
            })
        np.savez_compressed(proba_dir / f"{NAME}__{s}.npz", **{k: v.astype(np.float16) for k, v in proba.items()})
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        summary = " ".join(f"{r['arm']}@{r['budget']}={r['macro_f1']:.4f}" for r in rows)
        print(f"[T11-B77] seed={s} ({time.time() - t0:.1f}s): {summary}", flush=True)


if __name__ == "__main__":
    main()
