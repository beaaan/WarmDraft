"""Phase 5 GPU experiments:
  - T19 (`WarmDistill v2`): Unified Stage-1 (head_lr=1e-3, backbone_lr=3e-5, T=2.0,
    steps=500 [C<=14] / 1000 [C=77], zero-label teacher-marginal balancing) +
    Stage-2 universal self-anchored KL replay to frozen D_v2@0 with closed-form
    lambda(b, C) = 1 / (1 + b / max(16, 2*C)).
    Arms:
      * single : exact same single write writes[seed] as T11 distill.csv (seeds 0..5)
      * ens3   : 3-family cross-ensemble (opus_k, astra_k, neon_k), k = seed % 3 (seeds 0..5)
  - T20b (`DiacUDA`): Vietnamese diacritic-consistency distillation (same 3-family teacher
    scoring clean accented text; student PhoBERT sees 50% clean / 25% random 50%-word strip /
    25% full NFKD strip; evaluated on orig, unseen teencode, and nodiac at b in {0, 16, 64}).

Resumes cleanly per (dataset, arm, seed). Keeps all historical results/*.csv untouched.
Outputs:
  - results/p5_distill_v2.csv       (T19: single & ens3 across all 9 datasets, orig regime)
  - results/p5_vi_diac_gpu.csv      (T20b: ens3 vs diacuda across 5 VI datasets, orig/teencode/nodiac)
  - runs/proba/p5_distill_v2/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from encoders import BUDGETS, DEVICE, MODELS, VIETNAMESE, WARMUP, WEIGHT_DECAY, _encode, _predict, _texts
from experiment import write_files
from hybrid import SEEDS, _logits
from p4_perturb import apply_teencode, strip_vi_diacritics
from warmdraft import data, runner, writer
from warmdraft.metrics import evaluate

POOL = 4000
TEMP = 2.0
BACKBONE_LR = 3e-5
HEAD_LR = 1e-3
FT_LR = 2e-5
BATCH = 16
MAX_WEIGHT_RATIO = 4.0

WRITES_ORIG = data.ROOT / "writes"
WRITES_P5 = data.ROOT / "writes_p5"
VI_DS = ("vi_sms", "vi_ocd", "vsfc_topic", "vsmec", "vihsd")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_KEEP_RE = re.compile(r"(\[[A-Za-z_]+\]|<\w+>|https?://\S+|www\.\S+)", re.I)


def ok_writes(base: Path, ds: str, prefix: str) -> list[Path]:
    files = sorted((base / ds).glob(f"{prefix}_[0-9]*.json"))
    return [f for f in files if json.loads(f.read_text(encoding="utf-8")).get("status") == "ok"]


def _split_params(model):
    head_ids = {id(p) for n, p in model.named_parameters() if "classifier" in n}
    head = [p for p in model.parameters() if id(p) in head_ids]
    back = [p for p in model.parameters() if id(p) not in head_ids]
    return [
        {"params": back, "lr": BACKBONE_LR, "weight_decay": WEIGHT_DECAY},
        {"params": head, "lr": HEAD_LR, "weight_decay": WEIGHT_DECAY},
    ]


def _drop_random_half_diacritics(text: str, rng: np.random.Generator) -> str:
    """Stochastic 50%-word NFKD diacritic strip (zero teencode dictionary used)."""
    parts = _KEEP_RE.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        out.append(_WORD_RE.sub(lambda m: strip_vi_diacritics(m.group(0)) if rng.random() < 0.5 else m.group(0), part))
    return "".join(out)


def _compute_teacher_weights(pool_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-label teacher-marginal balanced example weights + temperature-scaled soft targets."""
    soft_t = torch.softmax(pool_logits / TEMP, dim=1)
    p_raw = torch.softmax(pool_logits, dim=1)
    p_bar = p_raw.mean(dim=0).clamp(min=1e-4)
    raw_alpha = p_bar.pow(-0.5)
    alpha = torch.clamp(raw_alpha, max=raw_alpha.min() * MAX_WEIGHT_RATIO)
    w_ex = (soft_t * alpha.unsqueeze(0)).sum(dim=1)
    w_ex = w_ex / w_ex.mean().clamp(min=1e-8)
    return soft_t, w_ex


@torch.no_grad()
def _predict_logits(model, enc: dict[str, torch.Tensor], batch: int = 256) -> torch.Tensor:
    model.eval()
    n = len(enc["input_ids"])
    parts = []
    for i in range(0, n, batch):
        b = {k: v[i : i + batch].to(DEVICE) for k, v in enc.items()}
        with torch.autocast(DEVICE, dtype=torch.float16):
            parts.append(model(**b).logits.float().cpu())
    return torch.cat(parts, dim=0)


def _trim_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Right-trim minibatch to actual non-pad length (mathematically identical, 2-4x faster)."""
    max_t = int(batch["attention_mask"].sum(dim=1).max().item())
    max_t = max(1, max_t)
    return {k: v[:, :max_t].to(DEVICE, non_blocking=True) for k, v in batch.items()}


def _gather_multi_view(views: list[dict[str, torch.Tensor]], idx: torch.Tensor, choice: torch.Tensor) -> dict[str, torch.Tensor]:
    """Gather per-example tokenized inputs from 3 views (0=clean, 1=half, 2=nodiac)."""
    keys = list(views[0].keys())
    out = {k: views[0][k][idx].clone() for k in keys}
    for v_id in (1, 2):
        mask = (choice == v_id)
        if mask.any():
            sub_idx = idx[mask]
            for k in keys:
                out[k][mask] = views[v_id][k][sub_idx]
    return _trim_batch(out)


def stage1_distill(
    model,
    pool_views: list[dict[str, torch.Tensor]],
    pool_logits: torch.Tensor,
    steps: int,
    seed: int,
    diac_aug: bool = False,
) -> int:
    n = len(pool_logits)
    soft_t, w_ex = _compute_teacher_weights(pool_logits)
    opt = torch.optim.AdamW(_split_params(model))
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE)
    gen = torch.Generator().manual_seed(seed)
    gen_v = torch.Generator().manual_seed(seed + 7777)
    model.train()
    step, order, pos = 0, torch.randperm(n, generator=gen), 0
    while step < steps:
        if pos >= n:
            order, pos = torch.randperm(n, generator=gen), 0
        b = order[pos : pos + BATCH]
        pos += BATCH
        if diac_aug:
            # 50% clean (0), 25% half-strip (1), 25% full-strip (2)
            u = torch.rand(len(b), generator=gen_v)
            choice = torch.where(u < 0.5, 0, torch.where(u < 0.75, 1, 2))
            batch = _gather_multi_view(pool_views, b, choice)
        else:
            batch = _trim_batch({k: v[b] for k, v in pool_views[0].items()})
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits = model(**batch).logits.float()
        per_ex_ce = -(soft_t[b].to(DEVICE) * F.log_softmax(logits / TEMP, dim=1)).sum(dim=1)
        loss = (TEMP * TEMP) * (w_ex[b].to(DEVICE) * per_ex_ce).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
    return steps


def stage2_self_anchor_ft(
    model,
    enc_lab: dict[str, torch.Tensor],
    y_lab: torch.Tensor,
    pool_views: list[dict[str, torch.Tensor]],
    d0_pool_logits: torch.Tensor,
    n_classes: int,
    seed: int,
    diac_aug: bool = False,
) -> tuple[int, float]:
    n_lab = len(y_lab)
    n_pool = len(d0_pool_logits)
    lam = 1.0 / (1.0 + n_lab / max(16.0, 2.0 * n_classes))
    soft_d0 = torch.softmax(d0_pool_logits / TEMP, dim=1)
    opt = torch.optim.AdamW(model.parameters(), lr=FT_LR, weight_decay=WEIGHT_DECAY)
    steps = max(20 * math.ceil(n_lab / BATCH), 200)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE)
    gen_l = torch.Generator().manual_seed(seed)
    gen_u = torch.Generator().manual_seed(seed + 1000)
    gen_v = torch.Generator().manual_seed(seed + 8888)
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
        batch_l = _trim_batch({k: v[bl] for k, v in enc_lab.items()})
        if diac_aug:
            u = torch.rand(len(bu), generator=gen_v)
            choice = torch.where(u < 0.5, 0, torch.where(u < 0.75, 1, 2))
            batch_u = _gather_multi_view(pool_views, bu, choice)
        else:
            batch_u = _trim_batch({k: v[bu] for k, v in pool_views[0].items()})
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits_l = model(**batch_l).logits.float()
        loss_l = F.cross_entropy(logits_l, y_lab[bl].to(DEVICE))
        scaler.scale(loss_l).backward()
        del logits_l, loss_l
        if lam > 0.0:
            with torch.autocast(DEVICE, dtype=torch.float16):
                logits_u = model(**batch_u).logits.float()
            loss_u = (lam * TEMP * TEMP) * F.cross_entropy(logits_u / TEMP, soft_d0[bu].to(DEVICE))
            scaler.scale(loss_u).backward()
            del logits_u, loss_u
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
    return steps, lam


def _teacher_logits_for_arm(name: str, prep, arm: str, seed: int) -> tuple[str, torch.Tensor, torch.Tensor, np.ndarray]:
    """Return (write_label, pool_logits, test_logits, pool_idx)."""
    n = prep.X_train.shape[0]
    pool_idx = np.random.default_rng(seed).choice(n, min(POOL, n), replace=False)
    spec = data.SPECS[name]
    if arm == "single":
        wf = write_files(name)[seed]
        rec = json.loads(wf.read_text(encoding="utf-8"))
        w = writer.parse(rec["reply"], prep.vocab, spec.label_names)
        t_mod = writer.build_model(w, seed)
        return wf.stem, _logits(t_mod, prep.X_train[pool_idx]), _logits(t_mod, prep.X_test), pool_idx
    else:
        # 3-family cross-ensemble (opus_k, astra_k, neon_k), k = seed % 3
        k = seed % 3
        wfs = [
            ok_writes(WRITES_ORIG, name, "opus")[k],
            ok_writes(WRITES_ORIG, name, "astra")[k],
            ok_writes(WRITES_P5, name, "neon")[k],
        ]
        p_sum, t_sum = None, None
        for wf in wfs:
            rec = json.loads(wf.read_text(encoding="utf-8"))
            w = writer.parse(rec["reply"], prep.vocab, spec.label_names)
            t_mod = writer.build_model(w, seed)
            pl = _logits(t_mod, prep.X_train[pool_idx])
            tl = _logits(t_mod, prep.X_test)
            p_sum = pl if p_sum is None else (p_sum + pl)
            t_sum = tl if t_sum is None else (t_sum + tl)
        return f"ens3_{k+1}", p_sum / 3.0, t_sum / 3.0, pool_idx


def main() -> None:
    runner.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["single", "ens3", "diacuda"],
                    choices=["single", "ens3", "diacuda"])
    ap.add_argument("--datasets", nargs="*", default=list(data.EVAL_DATASETS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    a = ap.parse_args()

    out_v2 = data.ROOT / "results" / "p5_distill_v2.csv"
    out_diac = data.ROOT / "results" / "p5_vi_diac_gpu.csv"
    proba_dir = data.ROOT / "runs" / "proba" / "p5_distill_v2"
    proba_dir.mkdir(parents=True, exist_ok=True)

    done_v2 = pd.read_csv(out_v2) if out_v2.exists() else pd.DataFrame(columns=["dataset", "arm", "seed"])
    have_v2 = set(zip(done_v2["dataset"], done_v2["arm"], done_v2["seed"].astype(int))) if len(done_v2) else set()

    done_diac = pd.read_csv(out_diac) if out_diac.exists() else pd.DataFrame(columns=["dataset", "arm", "seed"])
    have_diac = set(zip(done_diac["dataset"], done_diac["arm"], done_diac["seed"].astype(int))) if len(done_diac) else set()

    for name in a.datasets:
        is_vi = name in VIETNAMESE
        active_arms = [arm for arm in a.arms if (arm != "diacuda" or is_vi)]
        # Skip dataset if all requested arms/seeds are already done
        need_any = False
        for arm in active_arms:
            for s in a.seeds:
                if arm == "diacuda":
                    if (name, "diacuda", s) not in have_diac:
                        need_any = True
                else:
                    if (name, f"D_v2_{arm}", s) not in have_v2:
                        need_any = True
                    if is_vi and arm == "ens3" and (name, "D_v2_ens3", s) not in have_diac:
                        need_any = True
        if not need_any:
            print(f"[P5-GPU] {name}: already complete, skipping.")
            continue

        model_id = MODELS["vi" if is_vi else "en"]
        split, prep = data.load(name, "official"), runner.prepare(name, "official")
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        train_text = split.train["text"].tolist()
        test_orig = split.test["text"].tolist()
        test_encs = {"orig": _encode(tok, _texts(name, test_orig))}
        if is_vi:
            test_encs["teencode"] = _encode(tok, _texts(name, [apply_teencode(t) for t in test_orig]))
            test_encs["nodiac"] = _encode(tok, _texts(name, [strip_vi_diacritics(t) for t in test_orig]))
        s1_steps = 1000 if prep.n_classes > 16 else 500

        for arm in active_arms:
            arm_label = "diacuda" if arm == "diacuda" else f"D_v2_{arm}"
            diac_aug = (arm == "diacuda")
            budgets_run = (16, 64) if diac_aug else BUDGETS
            for s in a.seeds:
                if diac_aug:
                    if (name, "diacuda", s) in have_diac:
                        continue
                else:
                    if (name, arm_label, s) in have_v2 and (not (is_vi and arm == "ens3") or (name, arm_label, s) in have_diac):
                        continue

                t0 = time.time()
                wlabel, pool_logits, test_t_logits, pool_idx = _teacher_logits_for_arm(name, prep, arm, s)
                pool_raw = [train_text[i] for i in pool_idx]
                enc_clean = _encode(tok, _texts(name, pool_raw))
                if diac_aug:
                    rng_aug = np.random.default_rng(s + 31415)
                    enc_half = _encode(tok, _texts(name, [_drop_random_half_diacritics(t, rng_aug) for t in pool_raw]))
                    enc_nodiac = _encode(tok, _texts(name, [strip_vi_diacritics(t) for t in pool_raw]))
                    pool_views = [enc_clean, enc_half, enc_nodiac]
                else:
                    pool_views = [enc_clean]

                torch.manual_seed(s)
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_id, num_labels=prep.n_classes, local_files_only=True
                ).to(DEVICE)

                st1 = stage1_distill(model, pool_views, pool_logits, s1_steps, s, diac_aug=diac_aug)
                # Frozen Stage-1 self-anchor logits on clean unlabelled pool
                d0_pool_logits = _predict_logits(model, enc_clean, batch=256)
                state = {k: v.cpu() for k, v in model.state_dict().items()}

                # Evaluate b=0 across orig (and VI regimes if applicable)
                rows_v2, rows_diac = [], []
                proba_save = {"teacher_orig": torch.softmax(test_t_logits, dim=1).numpy().astype(np.float16)}
                t_m = evaluate(prep.y_test, torch.softmax(test_t_logits, dim=1).numpy())
                if not diac_aug:
                    rows_v2.append({
                        "dataset": name, "arm": f"W_{arm}", "budget": "0", "seed": s, "write": wlabel,
                        "steps": 0, "lam": 0.0, "macro_f1": t_m["macro_f1"], "pr_auc": t_m["pr_auc"], "accuracy": t_m["accuracy"],
                    })

                p0_orig = _predict(model, test_encs["orig"], batch=256)
                proba_save["D0_orig"] = p0_orig.astype(np.float16)
                m0 = evaluate(prep.y_test, p0_orig)
                if not diac_aug:
                    rows_v2.append({
                        "dataset": name, "arm": arm_label, "budget": "0", "seed": s, "write": wlabel,
                        "steps": st1, "lam": 0.0, "macro_f1": m0["macro_f1"], "pr_auc": m0["pr_auc"], "accuracy": m0["accuracy"],
                    })
                if is_vi and (diac_aug or arm == "ens3"):
                    for reg in ("orig", "teencode", "nodiac"):
                        pr = p0_orig if reg == "orig" else _predict(model, test_encs[reg], batch=256)
                        mr = evaluate(prep.y_test, pr)
                        rows_diac.append({
                            "dataset": name, "arm": arm_label, "budget": "0", "seed": s, "write": wlabel,
                            "regime": reg, "macro_f1": mr["macro_f1"], "accuracy": mr["accuracy"],
                        })

                for b in budgets_run:
                    idx = runner.labelled(prep, b, s)
                    enc_l = _encode(tok, _texts(name, [train_text[i] for i in idx]))
                    y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                    model.load_state_dict(state)
                    st2, lam = stage2_self_anchor_ft(model, enc_l, y_l, pool_views, d0_pool_logits, prep.n_classes, s, diac_aug=diac_aug)
                    pb_orig = _predict(model, test_encs["orig"], batch=256)
                    proba_save[f"D{b}_orig"] = pb_orig.astype(np.float16)
                    mb = evaluate(prep.y_test, pb_orig)
                    if not diac_aug:
                        rows_v2.append({
                            "dataset": name, "arm": arm_label, "budget": str(b), "seed": s, "write": wlabel,
                            "steps": st1 + st2, "lam": lam, "macro_f1": mb["macro_f1"], "pr_auc": mb["pr_auc"], "accuracy": mb["accuracy"],
                        })
                    if is_vi and (diac_aug or arm == "ens3") and b in (16, 64):
                        for reg in ("orig", "teencode", "nodiac"):
                            pr = pb_orig if reg == "orig" else _predict(model, test_encs[reg], batch=256)
                            mr = evaluate(prep.y_test, pr)
                            rows_diac.append({
                                "dataset": name, "arm": arm_label, "budget": str(b), "seed": s, "write": wlabel,
                                "regime": reg, "macro_f1": mr["macro_f1"], "accuracy": mr["accuracy"],
                            })

                del model
                torch.cuda.empty_cache()

                np.savez_compressed(proba_dir / f"{name}__{arm_label}__{s}.npz", **proba_save)
                if rows_v2 and (name, arm_label, s) not in have_v2:
                    pd.DataFrame(rows_v2).to_csv(out_v2, mode="a", header=not out_v2.exists(), index=False)
                    have_v2.add((name, arm_label, s))
                if rows_diac and (name, arm_label, s) not in have_diac:
                    pd.DataFrame(rows_diac).to_csv(out_diac, mode="a", header=not out_diac.exists(), index=False)
                    have_diac.add((name, arm_label, s))

                if rows_v2:
                    summary = " ".join(f"{r['arm']}@{r['budget']}={r['macro_f1']:.4f}" for r in rows_v2)
                else:
                    summary = " ".join(
                        f"{r['regime']}@{r['budget']}={r['macro_f1']:.4f}"
                        for r in rows_diac if r["budget"] in ("0", "64")
                    )
                print(f"[P5-GPU] {name} {arm_label} s={s} ({time.time() - t0:.1f}s): {summary}", flush=True)


if __name__ == "__main__":
    main()
