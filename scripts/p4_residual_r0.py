"""PREREG part 4, T10b-R0: Fair residual fine-tuning on frozen zero-label W@0 logits.

Fixes T10b's in-sample stacking starvation (where W@b fitted on `idx` already had 88-100% train
accuracy and CE 0.013-0.228 on `idx`). Here, frozen prior logits come strictly from zero-label
W@0 (`writer.build_model(w, s)`), which has never seen `idx`.

Per (dataset, budget in {16, 64, 256}, seed s in 0..5):
  - Logs W@0 train CE and train accuracy on `idx` (diagnostic contrast with T10b's W@b).
  - Fine-tunes DistilBERT / PhoBERT-base-v2 with zeroed classification head on top of W@0 logits
    using exact T9 recipe -> arm R0.

Resumes per (dataset, budget, seed); outputs results/p4_residual_r0.csv and runs/proba/p4_r0/.
Usage: uv run python scripts/p4_residual_r0.py [dataset ...]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from encoders import BUDGETS, DEVICE, MODELS, VIETNAMESE, _encode, _predict, _texts, finetune
from experiment import write_files
from hybrid import SEEDS, _logits
from warmdraft import data, runner, writer
from warmdraft.metrics import evaluate

OUT = data.ROOT / "results" / "p4_residual_r0.csv"
PROBA = data.ROOT / "runs" / "proba" / "p4_r0"


def main(names: list[str], out_root: Path = data.ROOT) -> None:
    runner.single_thread()
    out = out_root / "results" / "p4_residual_r0.csv"
    proba_dir = out_root / "runs" / "proba" / "p4_r0"
    out.parent.mkdir(parents=True, exist_ok=True)
    proba_dir.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out, dtype={"budget": str}) if out.exists() else pd.DataFrame(columns=["dataset", "budget", "seed"])
    have = set(zip(done.dataset, done.budget.astype(str), done.seed.astype(int))) if len(done) else set()

    for name in names:
        todo = [(b, s) for b in BUDGETS for s in SEEDS if (name, str(b), s) not in have]
        if not todo:
            continue
        writes = write_files(name)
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

        # Cache W@0 test logits per write/seed so we don't recompute 3 times across budgets
        w0_cache: dict[int, tuple[object, torch.Tensor]] = {}
        for b, s in todo:
            t0 = time.time()
            write = writes[s]
            if s not in w0_cache:
                rec = json.loads(write.read_text(encoding="utf-8"))
                w = writer.parse(rec["reply"], prep.vocab, data.SPECS[name].label_names)
                mlp0 = writer.build_model(w, s)
                w0_cache[s] = (mlp0, _logits(mlp0, prep.X_test))
            mlp0, prior_test = w0_cache[s]

            idx = runner.labelled(prep, b, s)
            prior_train = _logits(mlp0, prep.X_train[idx])
            y = torch.from_numpy(prep.y_train[idx].astype(np.int64))
            w0_ce = float(torch.nn.functional.cross_entropy(prior_train, y))
            w0_acc = float((prior_train.argmax(1) == y).float().mean())

            enc = _encode(tok, _get_texts(idx))
            torch.manual_seed(s)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_id, num_labels=prep.n_classes, local_files_only=True
            ).to(DEVICE)
            head = getattr(model.classifier, "out_proj", model.classifier)
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)

            steps = finetune(model, enc, y, s, prior=prior_train)
            proba = _predict(model, test_enc, prior=prior_test, batch=256)
            del model
            torch.cuda.empty_cache()

            m = evaluate(prep.y_test, proba)
            row = {
                "dataset": name,
                "budget": str(b),
                "seed": s,
                "write": write.stem,
                "arm": "R0",
                "steps": steps,
                "w0_train_ce": w0_ce,
                "w0_train_acc": w0_acc,
                "macro_f1": m["macro_f1"],
                "accuracy": m["accuracy"],
            }
            np.savez_compressed(proba_dir / f"{name}__{b}__{s}.npz", R0=proba.astype(np.float16))
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(
                f"[T10b-R0] {name} b={b} s={s} w0_ce={w0_ce:.3f} ({time.time() - t0:.1f}s): R0={m['macro_f1']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(data.EVAL_DATASETS))
    ap.add_argument("--out-dir", type=Path, default=data.ROOT)
    a = ap.parse_args()
    main(a.datasets, a.out_dir)
