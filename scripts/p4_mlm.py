"""PREREG part 4, T12b: Unsupervised MLM domain-adaptation control for T11.

For each (dataset, seed s in 0..5):
  Stage 1: 250 steps of standard dynamic BERT MLM (15% masking: 80% [MASK], 10% random, 10% keep)
           on the exact same 4,000 unlabelled texts as T11 (`rng(s)`), batch 16, AdamW lr 2e-5,
           wd 0.01, fp16, 10% warmup, zero teacher logits.
  Stage 2: Transfer adapted backbone to AutoModelForSequenceClassification (head seeded with `s`)
           and fine-tune on exact `b in {16, 64, 256}` labels with T9's `finetune`.

Resumes per (dataset, seed); outputs results/p4_mlm.csv and runs/proba/p4_mlm/.
Usage: uv run python scripts/p4_mlm.py [dataset ...]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from encoders import BUDGETS, DEVICE, LR, MODELS, VIETNAMESE, WARMUP, WEIGHT_DECAY, _encode, _predict, _texts, finetune
from hybrid import SEEDS
from warmdraft import data, runner
from warmdraft.metrics import evaluate

POOL, MLM_STEPS, BATCH = 4000, 250, 16
OUT = data.ROOT / "results" / "p4_mlm.csv"
PROBA = data.ROOT / "runs" / "proba" / "p4_mlm"


def _mask_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    special_ids: set[int],
    mask_token_id: int,
    vocab_size: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard BERT 15% MLM masking (80% [MASK], 10% random token, 10% unchanged)."""
    inputs = input_ids.clone()
    labels = torch.full_like(input_ids, -100)
    eligible = attention_mask.bool().clone()
    for sid in special_ids:
        eligible &= input_ids != sid

    probs = torch.rand(input_ids.shape, generator=gen)
    masked = (probs < 0.15) & eligible
    # Ensure at least one token is masked in the batch so cross-entropy is never NaN
    if not masked.any():
        elig_pos = eligible.nonzero(as_tuple=False)
        if len(elig_pos) > 0:
            r, c = elig_pos[0]
            masked[r, c] = True

    labels[masked] = input_ids[masked]
    choice = torch.rand(input_ids.shape, generator=gen)
    # 80% -> [MASK]
    rep_mask = masked & (choice < 0.8)
    inputs[rep_mask] = mask_token_id
    # 10% -> random token
    rep_rand = masked & (choice >= 0.8) & (choice < 0.9)
    if rep_rand.any():
        rand_ids = torch.randint(0, vocab_size, input_ids.shape, generator=gen, dtype=input_ids.dtype)
        inputs[rep_rand] = rand_ids[rep_rand]
    # Remaining 10% kept unchanged
    return inputs, labels


def run_mlm_stage1(model_id: str, tok, pool_enc: dict[str, torch.Tensor], seed: int) -> tuple[dict, float]:
    """250 steps of MLM on the unlabelled pool; returns CPU backbone state_dict and final loss."""
    torch.manual_seed(seed)
    mlm = AutoModelForMaskedLM.from_pretrained(model_id, local_files_only=True).to(DEVICE)
    n = pool_enc["input_ids"].shape[0]
    special_ids = set(tok.all_special_ids)
    mask_id = int(tok.mask_token_id)
    vocab_size = int(mlm.get_input_embeddings().weight.shape[0])

    opt = torch.optim.AdamW(mlm.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * MLM_STEPS), MLM_STEPS)
    scaler = torch.amp.GradScaler(DEVICE)
    gen = torch.Generator().manual_seed(seed)
    mask_gen = torch.Generator().manual_seed(seed + 7777)

    mlm.train()
    step, order, pos = 0, torch.randperm(n, generator=gen), 0
    last_loss = float("nan")
    while step < MLM_STEPS:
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
    backbone_state = {k: v.detach().cpu() for k, v in base.state_dict().items()}
    del mlm
    torch.cuda.empty_cache()
    return backbone_state, last_loss


def main(names: list[str], out_root: Path = data.ROOT) -> None:
    runner.single_thread()
    out = out_root / "results" / "p4_mlm.csv"
    proba_dir = out_root / "runs" / "proba" / "p4_mlm"
    out.parent.mkdir(parents=True, exist_ok=True)
    proba_dir.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["dataset", "seed"])
    have = set(zip(done.dataset, done.seed.astype(int))) if len(done) else set()

    for name in names:
        todo = [s for s in SEEDS if (name, s) not in have]
        if not todo:
            continue
        model_id = MODELS["vi" if name in VIETNAMESE else "en"]
        split, prep = data.load(name, "official"), runner.prepare(name)
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        train_raw = split.train["text"].tolist()
        test_enc = _encode(tok, _texts(name, split.test["text"].tolist()))
        seg_cache: dict[int, str] = {}

        def _get_texts(indices) -> list[str]:
            missing = [int(i) for i in indices if int(i) not in seg_cache]
            if missing:
                segs = _texts(name, [train_raw[i] for i in missing])
                for i, t in zip(missing, segs):
                    seg_cache[i] = t
            return [seg_cache[int(i)] for i in indices]

        n_train = prep.X_train.shape[0]
        for s in todo:
            t0 = time.time()
            pool = np.random.default_rng(s).choice(n_train, min(POOL, n_train), replace=False)
            pool_enc = _encode(tok, _get_texts(pool))
            backbone_state, mlm_loss = run_mlm_stage1(model_id, tok, pool_enc, s)

            proba = {}
            rows = []
            for b in BUDGETS:
                idx = runner.labelled(prep, b, s)
                enc_l = _encode(tok, _get_texts(idx))
                y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                torch.manual_seed(s)
                cls = AutoModelForSequenceClassification.from_pretrained(
                    model_id, num_labels=prep.n_classes, local_files_only=True
                ).to(DEVICE)
                getattr(cls, cls.base_model_prefix).load_state_dict(backbone_state, strict=True)
                ft_steps = finetune(cls, enc_l, y_l, s)
                p = _predict(cls, test_enc, batch=256)
                proba[f"M{b}"] = p
                m = evaluate(prep.y_test, p)
                rows.append({
                    "dataset": name,
                    "budget": str(b),
                    "seed": s,
                    "arm": "M",
                    "mlm_steps": MLM_STEPS,
                    "steps": MLM_STEPS + ft_steps,
                    "mlm_final_loss": mlm_loss,
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                })
                del cls
                torch.cuda.empty_cache()

            np.savez_compressed(proba_dir / f"{name}__{s}.npz", **{k: v.astype(np.float16) for k, v in proba.items()})
            pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
            summary = " ".join(f"M{r['budget']}={r['macro_f1']:.4f}" for r in rows)
            print(f"[T12b-MLM] {name} seed={s} mlm_loss={mlm_loss:.3f} ({time.time() - t0:.1f}s): {summary}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(data.EVAL_DATASETS))
    ap.add_argument("--out-dir", type=Path, default=data.ROOT)
    a = ap.parse_args()
    main(a.datasets, a.out_dir)
