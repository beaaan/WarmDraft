"""Tier-3 follow-up ablation (A2): Head-LR & Stage-1-step matched Banking77 controls.

Directly resolves the PhD debate critique of Banking77 Table III:
  In p4_b77_fix.py, D_b77 used Stage-1 1,000 steps + elevated head_lr=1e-3 (backbone 3e-5),
  while Plain DistilBERT (E) and 250-step MLM (M) kept uniform lr=2e-5 and 250 Stage-1 steps.

This script runs exact matched seeds 0..5, budgets {16, 64, 256} on banking77 (official):
  - E_hlr   : Plain DistilBERT fine-tuned with backbone_lr=3e-5, head_lr=1e-3 (same step count as T9)
  - M250_hlr: 250-step dynamic MLM (lr=2e-5) -> fine-tuned with backbone_lr=3e-5, head_lr=1e-3
  - M1k_hlr : 1,000-step dynamic MLM (lr=3e-5, matching D_b77's Stage-1 step count & backbone LR)
              -> fine-tuned with backbone_lr=3e-5, head_lr=1e-3

Resumes per seed; outputs results/p4_b77_headlr.csv.
"""

from __future__ import annotations

import math
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from encoders import BUDGETS, DEVICE, MODELS, WARMUP, WEIGHT_DECAY, _encode, _predict
from hybrid import SEEDS
from p4_b77_fix import BACKBONE_LR, BATCH, HEAD_LR, POOL, _split_params
from p4_mlm import _mask_tokens
from warmdraft import data, runner
from warmdraft.metrics import evaluate

NAME = "banking77"
OUT = data.ROOT / "results" / "p4_b77_headlr.csv"


def run_mlm(model_id: str, tok, pool_enc: dict[str, torch.Tensor], steps: int, lr: float, seed: int) -> tuple[dict, float]:
    torch.manual_seed(seed)
    mlm = AutoModelForMaskedLM.from_pretrained(model_id, local_files_only=True).to(DEVICE)
    n = pool_enc["input_ids"].shape[0]
    special_ids = set(tok.all_special_ids)
    mask_id = int(tok.mask_token_id)
    vocab_size = int(mlm.get_input_embeddings().weight.shape[0])

    opt = torch.optim.AdamW(mlm.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE)
    gen = torch.Generator().manual_seed(seed)
    mask_gen = torch.Generator().manual_seed(seed + 7777)

    mlm.train()
    step, order, pos = 0, torch.randperm(n, generator=gen), 0
    last_loss = float("nan")
    while step < steps:
        if pos >= n:
            order, pos = torch.randperm(n, generator=gen), 0
        b = order[pos : pos + BATCH]
        pos += BATCH
        ids = pool_enc["input_ids"][b]
        attn = pool_enc["attention_mask"][b]
        masked_ids, labels = _mask_tokens(ids, attn, special_ids, mask_id, vocab_size, mask_gen)
        batch = {
            "input_ids": masked_ids.to(DEVICE),
            "attention_mask": attn.to(DEVICE),
            "labels": labels.to(DEVICE),
        }
        with torch.autocast(DEVICE, dtype=torch.float16):
            loss = mlm(**batch).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(mlm.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        last_loss = float(loss.detach())
        step += 1

    base = getattr(mlm, mlm.base_model_prefix)
    state = {k: v.detach().cpu() for k, v in base.state_dict().items()}
    del mlm
    torch.cuda.empty_cache()
    return state, last_loss


def finetune_headlr(model, enc: dict[str, torch.Tensor], y: torch.Tensor, seed: int) -> int:
    """Fine-tune with elevated head_lr=1e-3 and backbone_lr=3e-5, same T9 step schedule."""
    n = len(y)
    opt = torch.optim.AdamW(_split_params(model))
    steps = max(20 * math.ceil(n / BATCH), 200)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE)
    gen = torch.Generator().manual_seed(seed)
    model.train()
    step, order, pos = 0, torch.randperm(n, generator=gen), 0
    while step < steps:
        if pos >= n:
            order, pos = torch.randperm(n, generator=gen), 0
        b = order[pos : pos + BATCH]
        pos += BATCH
        batch = {k: v[b].to(DEVICE) for k, v in enc.items()}
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits = model(**batch).logits.float()
        loss = torch.nn.functional.cross_entropy(logits, y[b].to(DEVICE))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
    return steps


def summarize() -> None:
    df = pd.read_csv(OUT)
    b77 = pd.read_csv(data.ROOT / "results" / "p4_b77_fix.csv")
    mlm_old = pd.read_csv(data.ROOT / "results" / "p4_mlm.csv")
    hyb = pd.read_csv(data.ROOT / "results" / "hybrid.csv")

    print("\n=== BANKING77 HEAD-LR & STEP-MATCHED SUMMARY (seeds 0..5, df=5) ===")
    print(df.groupby(["arm", "budget"])["macro_f1"].agg(["count", "mean", "std"]).round(4))

    for b in (16, 64, 256):
        print(f"\n--- Budget b = {b} ---")
        d_arm = "D_b77_kl" if b == 16 else "D_b77_plain"
        d_s = b77[(b77["arm"] == d_arm) & (b77["budget"] == b)].set_index("seed")["macro_f1"]
        e_old = hyb[(hyb["dataset"] == NAME) & (hyb["arm"] == "E") & (hyb["budget"] == b)].set_index("seed")["macro_f1"]
        m_old = mlm_old[(mlm_old["dataset"] == NAME) & (mlm_old["budget"] == b)].set_index("seed")["macro_f1"]
        print(f"  Reference {d_arm:11s}: {d_s.mean():.4f} | old E(2e-5): {e_old.mean():.4f} | old M250(2e-5): {m_old.mean():.4f}")
        for arm in ("E_hlr", "M250_hlr", "M1k_hlr"):
            a_s = df[(df["arm"] == arm) & (df["budget"] == b)].set_index("seed")["macro_f1"]
            diff = d_s - a_s
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            ci = stats.t.ppf(0.975, df=len(diff) - 1) * se
            sig = "*" if (diff.mean() - ci > 0) else ""
            print(
                f"  {arm:10s}: {a_s.mean():.4f} | {d_arm} - {arm} = {diff.mean():+.4f} "
                f"[{diff.mean()-ci:+.4f}, {diff.mean()+ci:+.4f}]{sig}"
            )


def main() -> None:
    runner.single_thread()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["seed"])
    have = set(done["seed"].astype(int)) if len(done) else set()
    todo = [s for s in SEEDS if s not in have]

    if todo:
        model_id = MODELS["en"]
        split, prep = data.load(NAME, "official"), runner.prepare(NAME)
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        train_text = split.train["text"].tolist()
        test_enc = _encode(tok, split.test["text"].tolist())
        n_train = prep.X_train.shape[0]

        for s in todo:
            t0 = time.time()
            pool = np.random.default_rng(s).choice(n_train, min(POOL, n_train), replace=False)
            pool_enc = _encode(tok, [train_text[i] for i in pool])

            # Stage-1 MLM backbones (250-step lr=2e-5 and 1,000-step lr=3e-5)
            state_m250, loss_m250 = run_mlm(model_id, tok, pool_enc, steps=250, lr=2e-5, seed=s)
            state_m1k, loss_m1k = run_mlm(model_id, tok, pool_enc, steps=1000, lr=BACKBONE_LR, seed=s)

            arm_configs = [
                ("E_hlr", None, 0, float("nan")),
                ("M250_hlr", state_m250, 250, loss_m250),
                ("M1k_hlr", state_m1k, 1000, loss_m1k),
            ]
            rows = []
            for b in BUDGETS:
                idx = runner.labelled(prep, b, s)
                enc_l = _encode(tok, [train_text[i] for i in idx])
                y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                for arm_name, b_state, s1_steps, mlm_loss in arm_configs:
                    torch.manual_seed(s)
                    cls = AutoModelForSequenceClassification.from_pretrained(
                        model_id, num_labels=prep.n_classes, local_files_only=True
                    ).to(DEVICE)
                    if b_state is not None:
                        getattr(cls, cls.base_model_prefix).load_state_dict(b_state, strict=True)
                    ft_steps = finetune_headlr(cls, enc_l, y_l, s)
                    p = _predict(cls, test_enc, batch=256)
                    m = evaluate(prep.y_test, p)
                    rows.append({
                        "dataset": NAME,
                        "budget": int(b),
                        "seed": s,
                        "arm": arm_name,
                        "s1_steps": s1_steps,
                        "steps": s1_steps + ft_steps,
                        "mlm_final_loss": mlm_loss,
                        "macro_f1": m["macro_f1"],
                        "accuracy": m["accuracy"],
                    })
                    del cls
                    torch.cuda.empty_cache()

            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            msg = " ".join(f"{r['arm']}@{r['budget']}={r['macro_f1']:.3f}" for r in rows)
            print(f"[A2-B77-HLR] seed={s} ({time.time() - t0:.1f}s): {msg}", flush=True)

    summarize()


if __name__ == "__main__":
    main()
