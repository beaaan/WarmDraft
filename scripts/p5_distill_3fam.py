"""PREREG Part 5 Amendment — T19-R & T20b-R: Fast Regime-Matched Distillation with
Gemini-4-Neon & 3-Family Consensus Teachers + Vietnamese Diacritic-Consistency Distillation (DiacUDA).

Uses the exact proven regime-matched distillation schedule (zero new hyperparameters):
  - C <= 14: T11 recipe (250 steps, lr=2e-5, T=1.0, plain T9 Stage-2 fine-tuning)
  - C = 77 (banking77): T11-B77 recipe (1,000 steps, head_lr=1e-3, backbone_lr=3e-5, T=2.0;
    Stage-2 KL replay to teacher ONLY when b < C [b=16], plain T9 FT when b >= 64).

Arms:
  - ens3    : 3-family cross-ensemble teacher (opus_k, astra_k, neon_k), k = seed % 3 (all 9 datasets, seeds 0..5)
  - neon    : single gemini-4-neon teacher neon_k, k = seed % 3 (all 9 datasets, seeds 0..5)
  - diacuda : Diacritic-Consistency Distillation on 5 VI datasets (same 3-family teacher on clean x;
              student PhoBERT sees 50% clean / 25% 50%-word NFKD strip / 25% full NFKD strip in Stage 1;
              plain T9 Stage 2; evaluated on orig, unseen teencode, and nodiac at b in {0, 16, 64}).

Outputs:
  - results/p5_distill_3fam.csv   (T19-R: D_ens3, D_neon, W_ens3, W_neon on orig across 9 datasets)
  - results/p5_vi_diac_gpu.csv    (T20b-R: D_ens3 vs diacuda on orig/teencode/nodiac across 5 VI datasets)
  - runs/proba/p5_distill_3fam/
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
from hybrid import SEEDS, _logits
from p4_perturb import apply_teencode, strip_vi_diacritics
from warmdraft import data, runner, writer
from warmdraft.metrics import evaluate

POOL = 4000
BATCH = 16
T11_STEPS = 250
T11_LR = 2e-5
B77_STEPS = 1000
B77_TEMP = 2.0
B77_BACKBONE_LR = 3e-5
B77_HEAD_LR = 1e-3

WRITES_ORIG = data.ROOT / "writes"
WRITES_P5 = data.ROOT / "writes_p5"
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_KEEP_RE = re.compile(r"(\[[A-Za-z_]+\]|<\w+>|https?://\S+|www\.\S+)", re.I)


def ok_writes(base: Path, ds: str, prefix: str) -> list[Path]:
    files = sorted((base / ds).glob(f"{prefix}_[0-9]*.json"))
    return [f for f in files if json.loads(f.read_text(encoding="utf-8")).get("status") == "ok"]


def _trim_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    max_t = max(1, int(batch["attention_mask"].sum(dim=1).max().item()))
    return {k: v[:, :max_t].to(DEVICE, non_blocking=True) for k, v in batch.items()}


def _gather_multi_view(views: list[dict[str, torch.Tensor]], idx: torch.Tensor, choice: torch.Tensor, pad_id: int = 1) -> dict[str, torch.Tensor]:
    keys = list(views[0].keys())
    max_w = max(v["input_ids"].shape[1] for v in views)
    n = len(idx)
    out = {}
    for k in keys:
        fill = pad_id if k == "input_ids" else 0
        buf = torch.full((n, max_w), fill, dtype=views[0][k].dtype)
        for v_id, v in enumerate(views):
            mask = (choice == v_id)
            if mask.any():
                src = v[k][idx[mask]]
                buf[mask, : src.shape[1]] = src
        out[k] = buf
    return _trim_batch(out)


def _drop_random_half_diacritics(text: str, rng: np.random.Generator) -> str:
    parts = _KEEP_RE.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        out.append(_WORD_RE.sub(lambda m: strip_vi_diacritics(m.group(0)) if rng.random() < 0.5 else m.group(0), part))
    return "".join(out)


def _split_params(model):
    head_ids = {id(p) for n, p in model.named_parameters() if "classifier" in n}
    head = [p for p in model.parameters() if id(p) in head_ids]
    back = [p for p in model.parameters() if id(p) not in head_ids]
    return [
        {"params": back, "lr": B77_BACKBONE_LR, "weight_decay": WEIGHT_DECAY},
        {"params": head, "lr": B77_HEAD_LR, "weight_decay": WEIGHT_DECAY},
    ]


def stage1_distill(
    model,
    pool_views: list[dict[str, torch.Tensor]],
    pool_logits: torch.Tensor,
    n_classes: int,
    seed: int,
    diac_aug: bool = False,
    pad_id: int = 1,
) -> int:
    many = (n_classes > 16)
    steps = B77_STEPS if many else T11_STEPS
    temp = B77_TEMP if many else 1.0
    soft_t = torch.softmax(pool_logits / temp, dim=1)
    opt = (
        torch.optim.AdamW(_split_params(model), foreach=False)
        if many
        else torch.optim.AdamW(model.parameters(), lr=T11_LR, weight_decay=WEIGHT_DECAY, foreach=False)
    )
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE)
    gen = torch.Generator().manual_seed(seed)
    gen_v = torch.Generator().manual_seed(seed + 7777)
    n = len(pool_logits)
    model.train()
    step, order, pos = 0, torch.randperm(n, generator=gen), 0
    while step < steps:
        if pos >= n:
            order, pos = torch.randperm(n, generator=gen), 0
        b = order[pos : pos + BATCH]
        pos += BATCH
        if diac_aug:
            u = torch.rand(len(b), generator=gen_v)
            choice = torch.where(u < 0.5, 0, torch.where(u < 0.75, 1, 2))
            batch = _gather_multi_view(pool_views, b, choice, pad_id=pad_id)
        else:
            batch = _trim_batch({k: v[b] for k, v in pool_views[0].items()})
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits = model(**batch).logits.float()
        loss = (temp * temp) * F.cross_entropy(logits / temp, soft_t[b].to(DEVICE))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
    return steps


def stage2_finetune(
    model,
    enc_lab: dict[str, torch.Tensor],
    y_lab: torch.Tensor,
    seed: int,
    kl_pool: dict[str, torch.Tensor] | None = None,
    kl_logits: torch.Tensor | None = None,
) -> int:
    """Exact T9 fine-tuning (plain when b >= C; adds T11-B77 KL replay ONLY when b < C)."""
    n_lab = len(y_lab)
    steps = max(20 * math.ceil(n_lab / BATCH), 200)
    opt = torch.optim.AdamW(model.parameters(), lr=T11_LR, weight_decay=WEIGHT_DECAY, foreach=False)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE)
    gen_l = torch.Generator().manual_seed(seed)
    ord_l, pos_l = torch.randperm(n_lab, generator=gen_l), 0

    use_kl = (kl_pool is not None and kl_logits is not None)
    if use_kl:
        n_pool = len(kl_logits)
        soft_t = torch.softmax(kl_logits / B77_TEMP, dim=1)
        gen_u = torch.Generator().manual_seed(seed + 1000)
        ord_u, pos_u = torch.randperm(n_pool, generator=gen_u), 0

    model.train()
    step = 0
    while step < steps:
        if pos_l >= n_lab:
            ord_l, pos_l = torch.randperm(n_lab, generator=gen_l), 0
        bl = ord_l[pos_l : pos_l + BATCH]
        pos_l += BATCH
        batch_l = _trim_batch({k: v[bl] for k, v in enc_lab.items()})
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits_l = model(**batch_l).logits.float()
        loss_l = F.cross_entropy(logits_l, y_lab[bl].to(DEVICE))
        scaler.scale(loss_l).backward()
        del logits_l, loss_l
        if use_kl:
            if pos_u >= n_pool:
                ord_u, pos_u = torch.randperm(n_pool, generator=gen_u), 0
            bu = ord_u[pos_u : pos_u + BATCH]
            pos_u += BATCH
            batch_u = _trim_batch({k: v[bu] for k, v in kl_pool.items()})
            with torch.autocast(DEVICE, dtype=torch.float16):
                logits_u = model(**batch_u).logits.float()
            loss_u = (B77_TEMP * B77_TEMP) * F.cross_entropy(logits_u / B77_TEMP, soft_t[bu].to(DEVICE))
            scaler.scale(loss_u).backward()
            del logits_u, loss_u
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
    return steps


def _teacher_logits(name: str, prep, arm: str, seed: int) -> tuple[str, torch.Tensor, torch.Tensor, np.ndarray]:
    n = prep.X_train.shape[0]
    pool_idx = np.random.default_rng(seed).choice(n, min(POOL, n), replace=False)
    spec = data.SPECS[name]
    k = seed % 3
    if arm == "neon":
        wf = ok_writes(WRITES_P5, name, "neon")[k]
        rec = json.loads(wf.read_text(encoding="utf-8"))
        w = writer.parse(rec["reply"], prep.vocab, spec.label_names)
        t_mod = writer.build_model(w, seed)
        return wf.stem, _logits(t_mod, prep.X_train[pool_idx]), _logits(t_mod, prep.X_test), pool_idx
    else:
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
    ap.add_argument("--arms", nargs="+", default=["ens3", "diacuda", "neon"],
                    choices=["ens3", "neon", "diacuda"])
    ap.add_argument("--datasets", nargs="*", default=list(data.EVAL_DATASETS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    a = ap.parse_args()

    out_main = data.ROOT / "results" / "p5_distill_3fam.csv"
    out_diac = data.ROOT / "results" / "p5_vi_diac_gpu.csv"
    proba_dir = data.ROOT / "runs" / "proba" / "p5_distill_3fam"
    proba_dir.mkdir(parents=True, exist_ok=True)

    done_m = pd.read_csv(out_main) if out_main.exists() else pd.DataFrame(columns=["dataset", "arm", "seed"])
    have_m = set(zip(done_m["dataset"], done_m["arm"], done_m["seed"].astype(int))) if len(done_m) else set()
    done_d = pd.read_csv(out_diac) if out_diac.exists() else pd.DataFrame(columns=["dataset", "arm", "seed"])
    have_d = set(zip(done_d["dataset"], done_d["arm"], done_d["seed"].astype(int))) if len(done_d) else set()

    for name in a.datasets:
        is_vi = name in VIETNAMESE
        active = [arm for arm in a.arms if (arm != "diacuda" or is_vi)]
        need_any = False
        for arm in active:
            lbl = "diacuda" if arm == "diacuda" else f"D_{arm}"
            for s in a.seeds:
                if arm == "diacuda":
                    if (name, "diacuda", s) not in have_d:
                        need_any = True
                else:
                    if (name, lbl, s) not in have_m:
                        need_any = True
                    if is_vi and arm == "ens3" and (name, lbl, s) not in have_d:
                        need_any = True
        if not need_any:
            print(f"[P5-3FAM] {name}: already done.")
            continue

        model_id = MODELS["vi" if is_vi else "en"]
        split, prep = data.load(name, "official"), runner.prepare(name, "official")
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        train_text = split.train["text"].tolist()
        test_orig = split.test["text"].tolist()
        # Pre-segment Vietnamese train texts once if small enough (<= 30k)
        train_seg = _texts(name, train_text) if (is_vi and len(train_text) <= 30000) else None
        test_encs = {"orig": _encode(tok, _texts(name, test_orig))}
        if is_vi:
            test_encs["teencode"] = _encode(tok, _texts(name, [apply_teencode(t) for t in test_orig]))
            test_encs["nodiac"] = _encode(tok, _texts(name, [strip_vi_diacritics(t) for t in test_orig]))

        for arm in active:
            lbl = "diacuda" if arm == "diacuda" else f"D_{arm}"
            diac_aug = (arm == "diacuda")
            budgets_run = (16, 64) if diac_aug else BUDGETS

            for s in a.seeds:
                if diac_aug and (name, "diacuda", s) in have_d:
                    continue
                if not diac_aug and (name, lbl, s) in have_m and (not (is_vi and arm == "ens3") or (name, lbl, s) in have_d):
                    continue

                t0 = time.time()
                wlabel, pool_logits, test_t_logits, pool_idx = _teacher_logits(name, prep, arm, s)
                if train_seg is not None:
                    enc_clean = _encode(tok, [train_seg[i] for i in pool_idx])
                else:
                    enc_clean = _encode(tok, _texts(name, [train_text[i] for i in pool_idx]))
                if diac_aug:
                    pool_raw = [train_text[i] for i in pool_idx]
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

                st1 = stage1_distill(
                    model, pool_views, pool_logits, prep.n_classes, s,
                    diac_aug=diac_aug, pad_id=int(tok.pad_token_id or 1),
                )
                state = {k: v.cpu() for k, v in model.state_dict().items()}

                rows_m, rows_d = [], []
                proba_save = {"teacher_orig": torch.softmax(test_t_logits, dim=1).numpy().astype(np.float16)}
                tm = evaluate(prep.y_test, torch.softmax(test_t_logits, dim=1).numpy())
                if not diac_aug:
                    rows_m.append({
                        "dataset": name, "arm": f"W_{arm}", "budget": "0", "seed": s, "write": wlabel,
                        "steps": 0, "macro_f1": tm["macro_f1"], "pr_auc": tm["pr_auc"], "accuracy": tm["accuracy"],
                    })

                p0 = _predict(model, test_encs["orig"], batch=32)
                proba_save["D0_orig"] = p0.astype(np.float16)
                m0 = evaluate(prep.y_test, p0)
                if not diac_aug:
                    rows_m.append({
                        "dataset": name, "arm": lbl, "budget": "0", "seed": s, "write": wlabel,
                        "steps": st1, "macro_f1": m0["macro_f1"], "pr_auc": m0["pr_auc"], "accuracy": m0["accuracy"],
                    })
                if is_vi and (diac_aug or arm == "ens3"):
                    for reg in ("orig", "teencode", "nodiac"):
                        pr = p0 if reg == "orig" else _predict(model, test_encs[reg], batch=64)
                        mr = evaluate(prep.y_test, pr)
                        rows_d.append({
                            "dataset": name, "arm": lbl, "budget": "0", "seed": s, "write": wlabel,
                            "regime": reg, "macro_f1": mr["macro_f1"], "accuracy": mr["accuracy"],
                        })

                for b in budgets_run:
                    idx = runner.labelled(prep, b, s)
                    if train_seg is not None:
                        enc_l = _encode(tok, [train_seg[i] for i in idx])
                    else:
                        enc_l = _encode(tok, _texts(name, [train_text[i] for i in idx]))
                    y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                    model.load_state_dict(state)
                    # KL replay ONLY when b < C (unseen classes exist: Banking77 at b=16)
                    use_kl = (b < prep.n_classes)
                    st2 = stage2_finetune(
                        model, enc_l, y_l, s,
                        kl_pool=enc_clean if use_kl else None,
                        kl_logits=pool_logits if use_kl else None,
                    )
                    pb = _predict(model, test_encs["orig"], batch=32)
                    proba_save[f"D{b}_orig"] = pb.astype(np.float16)
                    mb = evaluate(prep.y_test, pb)
                    if not diac_aug:
                        rows_m.append({
                            "dataset": name, "arm": lbl, "budget": str(b), "seed": s, "write": wlabel,
                            "steps": st1 + st2, "macro_f1": mb["macro_f1"], "pr_auc": mb["pr_auc"], "accuracy": mb["accuracy"],
                        })
                    if is_vi and (diac_aug or arm == "ens3") and b in (16, 64):
                        for reg in ("orig", "teencode", "nodiac"):
                            pr = pb if reg == "orig" else _predict(model, test_encs[reg], batch=64)
                            mr = evaluate(prep.y_test, pr)
                            rows_d.append({
                                "dataset": name, "arm": lbl, "budget": str(b), "seed": s, "write": wlabel,
                                "regime": reg, "macro_f1": mr["macro_f1"], "accuracy": mr["accuracy"],
                            })

                del model
                torch.cuda.empty_cache()

                np.savez_compressed(proba_dir / f"{name}__{lbl}__{s}.npz", **proba_save)
                if rows_m and (name, lbl, s) not in have_m:
                    pd.DataFrame(rows_m).to_csv(out_main, mode="a", header=not out_main.exists(), index=False)
                    have_m.add((name, lbl, s))
                if rows_d and (name, lbl, s) not in have_d:
                    pd.DataFrame(rows_d).to_csv(out_diac, mode="a", header=not out_diac.exists(), index=False)
                    have_d.add((name, lbl, s))

                if rows_m:
                    summary = " ".join(f"{r['arm']}@{r['budget']}={r['macro_f1']:.4f}" for r in rows_m)
                else:
                    summary = " ".join(
                        f"{r['regime']}@{r['budget']}={r['macro_f1']:.4f}"
                        for r in rows_d if r["budget"] in ("0", "64")
                    )
                print(f"[P5-3FAM] {name} {lbl} s={s} ({time.time() - t0:.1f}s): {summary}", flush=True)


if __name__ == "__main__":
    main()
