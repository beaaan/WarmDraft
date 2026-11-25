"""PREREG Part 5 Follow-up Amendment (T22): Leak-Free VI SMS Distillation.

Runs PhoBERT-base-v2 (pyvi segmented) on both strictly leak-free VI SMS splits:
  - vi_sms / dedup_grouped  (2,079 train / 519 test; 0% exact overlap)
  - vi_sms / heldout_batch  (2,006 train / 741 test; 0% exact overlap + chronological batch shift)

Stage-1 unlabelled pools are drawn strictly from each split's own train set (zero test overlap);
vocabulary and all writer drafts already depend only on data.vocab_pool("vi_sms") (the intersection
of all three schemes' train sets).

Arms (seeds 0..5, exact T11 / T19-R schedule: 250 steps Stage 1, lr=2e-5, T=1.0; plain T9 Stage 2):
  - E      : Plain PhoBERT fine-tuned from scratch at b in {16, 64, 256}
  - D_neon : Single gemini-4-neon teacher distilled into PhoBERT at b in {0, 16, 64, 256} (+ W_neon@0)
  - D_ens3 : 3-family consensus teacher distilled into PhoBERT at b in {0, 16, 64, 256} (+ W_ens3@0)

Output: results/p5_vi_sms_leakfree_distill.csv
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from encoders import BUDGETS, DEVICE, MODELS, _encode, _predict, _texts
from hybrid import SEEDS
from p5_distill_3fam import _teacher_logits, stage1_distill, stage2_finetune
from warmdraft import data, runner
from warmdraft.metrics import evaluate

SCHEMES = ("dedup_grouped", "heldout_batch")


def main() -> None:
    runner.single_thread()
    out_path = data.ROOT / "results" / "p5_vi_sms_leakfree_distill.csv"
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame(columns=["scheme", "arm", "seed"])
    have = set(zip(done["scheme"], done["arm"], done["seed"].astype(int))) if len(done) else set()

    model_id = MODELS["vi"]
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    t_all = time.time()

    for scheme in SCHEMES:
        split = data.load("vi_sms", scheme)
        prep = runner.prepare("vi_sms", scheme)
        train_seg = _texts("vi_sms", split.train["text"].tolist())
        test_enc = _encode(tok, _texts("vi_sms", split.test["text"].tolist()))

        # 1. Plain PhoBERT baseline E at b in {16, 64, 256}
        for s in SEEDS:
            if (scheme, "E", s) in have:
                continue
            t0 = time.time()
            rows = []
            for b in BUDGETS:
                idx = runner.labelled(prep, b, s)
                enc_l = _encode(tok, [train_seg[i] for i in idx])
                y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                torch.manual_seed(s)
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_id, num_labels=prep.n_classes, local_files_only=True
                ).to(DEVICE)
                st = stage2_finetune(model, enc_l, y_l, s)
                pb = _predict(model, test_enc, batch=32)
                mb = evaluate(prep.y_test, pb)
                rows.append({
                    "dataset": "vi_sms", "scheme": scheme, "arm": "E", "budget": str(b), "seed": s,
                    "write": "none", "steps": st,
                    "macro_f1": mb["macro_f1"], "pr_auc": mb["pr_auc"],
                    "recall_at_5fpr": mb["recall_at_5fpr"], "accuracy": mb["accuracy"],
                })
                del model
                torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
            have.add((scheme, "E", s))
            summ = " ".join(f"@{r['budget']}={r['macro_f1']:.3f}(PR={r['pr_auc']:.3f})" for r in rows)
            print(f"[T22] vi_sms/{scheme} E s={s} ({time.time() - t0:.1f}s): {summ}", flush=True)

        # 2. Distilled arms: D_neon and D_ens3 at b in {0, 16, 64, 256}
        for arm in ("neon", "ens3"):
            lbl = f"D_{arm}"
            for s in SEEDS:
                if (scheme, lbl, s) in have:
                    continue
                t0 = time.time()
                wlabel, pool_logits, test_t_logits, pool_idx = _teacher_logits("vi_sms", prep, arm, s)
                enc_pool = _encode(tok, [train_seg[i] for i in pool_idx])

                torch.manual_seed(s)
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_id, num_labels=prep.n_classes, local_files_only=True
                ).to(DEVICE)
                st1 = stage1_distill(model, [enc_pool], pool_logits, prep.n_classes, s, diac_aug=False)
                state = {k: v.cpu() for k, v in model.state_dict().items()}

                rows = []
                tm = evaluate(prep.y_test, torch.softmax(test_t_logits, dim=1).numpy())
                rows.append({
                    "dataset": "vi_sms", "scheme": scheme, "arm": f"W_{arm}", "budget": "0", "seed": s,
                    "write": wlabel, "steps": 0,
                    "macro_f1": tm["macro_f1"], "pr_auc": tm["pr_auc"],
                    "recall_at_5fpr": tm["recall_at_5fpr"], "accuracy": tm["accuracy"],
                })

                p0 = _predict(model, test_enc, batch=32)
                m0 = evaluate(prep.y_test, p0)
                rows.append({
                    "dataset": "vi_sms", "scheme": scheme, "arm": lbl, "budget": "0", "seed": s,
                    "write": wlabel, "steps": st1,
                    "macro_f1": m0["macro_f1"], "pr_auc": m0["pr_auc"],
                    "recall_at_5fpr": m0["recall_at_5fpr"], "accuracy": m0["accuracy"],
                })

                for b in BUDGETS:
                    idx = runner.labelled(prep, b, s)
                    enc_l = _encode(tok, [train_seg[i] for i in idx])
                    y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                    model.load_state_dict(state)
                    st2 = stage2_finetune(model, enc_l, y_l, s)
                    pb = _predict(model, test_enc, batch=32)
                    mb = evaluate(prep.y_test, pb)
                    rows.append({
                        "dataset": "vi_sms", "scheme": scheme, "arm": lbl, "budget": str(b), "seed": s,
                        "write": wlabel, "steps": st1 + st2,
                        "macro_f1": mb["macro_f1"], "pr_auc": mb["pr_auc"],
                        "recall_at_5fpr": mb["recall_at_5fpr"], "accuracy": mb["accuracy"],
                    })

                del model
                torch.cuda.empty_cache()

                pd.DataFrame(rows).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
                have.add((scheme, lbl, s))
                summ = " ".join(
                    f"{r['arm']}@{r['budget']}={r['macro_f1']:.3f}(PR={r['pr_auc']:.3f})"
                    for r in rows if r["arm"] == lbl
                )
                print(f"[T22] vi_sms/{scheme} {lbl} s={s} ({time.time() - t0:.1f}s): {summ}", flush=True)

    print(f"[T22] Complete in {time.time() - t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
