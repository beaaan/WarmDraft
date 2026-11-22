"""PREREG part 4, T11-ext (seeds 6..11 -> n=12), T15 GPU Vietnamese robustness, & PhoBERT seg ablation.

Part A (results/p4_t11_ext.csv, runs/proba/p4_t11_ext/):
  All 9 datasets, fresh seeds 6..11 (seed s uses accepted write writes[s % 6]), exact T10/T11 recipes:
    W@0, W@16, W@64, W@256   (written BoW MLP, runner.single_thread)
    E@16, E@64, E@256        (plain fine-tuned DistilBERT / PhoBERT-base-v2)
    D@0, D@16, D@64, D@256   (distilled from W@0 over 4,000 unlabelled texts, then fine-tuned)
  On the 5 Vietnamese datasets, while E@64, D@0, and D@64 are in GPU memory, also evaluates
  test-time `nodiac` and `teencode` perturbations -> results/p4_vi_robust_gpu.csv (zero extra training).

Part B (results/p4_phobert_seg.csv):
  On vi_sms and vsfc_topic (seeds 0..5, budgets 16 and 64), runs E_noseg and D_noseg (PhoBERT on
  raw unsegmented whitespace text instead of pyvi) to quantify the effect of word segmentation.

Resumes cleanly per (dataset, seed). Usage: uv run python scripts/p4_t11_ext.py [--skip-seg] [dataset ...]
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
from hybrid import _logits
from p4_perturb import apply_teencode, strip_vi_diacritics
from warmdraft import data, runner, writer
from warmdraft.metrics import evaluate
from warmdraft.model import train

EXT_SEEDS = range(6, 12)
POOL, DISTIL_STEPS = 4000, 250

OUT_EXT = data.ROOT / "results" / "p4_t11_ext.csv"
PROBA_EXT = data.ROOT / "runs" / "proba" / "p4_t11_ext"
OUT_ROB = data.ROOT / "results" / "p4_vi_robust_gpu.csv"
OUT_SEG = data.ROOT / "results" / "p4_phobert_seg.csv"


def _load_cls(model_id: str, n_classes: int, seed: int):
    torch.manual_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=n_classes, local_files_only=True
    ).to(DEVICE)


def run_ext(names: list[str], out_root: Path = data.ROOT) -> None:
    out_ext = out_root / "results" / "p4_t11_ext.csv"
    proba_ext = out_root / "runs" / "proba" / "p4_t11_ext"
    out_rob = out_root / "results" / "p4_vi_robust_gpu.csv"
    out_ext.parent.mkdir(parents=True, exist_ok=True)
    proba_ext.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out_ext) if out_ext.exists() else pd.DataFrame(columns=["dataset", "seed"])
    have = set(zip(done.dataset, done.seed.astype(int))) if len(done) else set()

    for name in names:
        todo = [s for s in EXT_SEEDS if (name, s) not in have]
        if not todo:
            continue
        is_vi = name in VIETNAMESE
        model_id = MODELS["vi" if is_vi else "en"]
        writes = write_files(name)
        split, prep = data.load(name, "official"), runner.prepare(name)
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        train_raw = split.train["text"].tolist()
        test_raw = split.test["text"].tolist()
        test_enc = _encode(tok, _texts(name, test_raw))

        pert_encs = None
        if is_vi:
            pert_encs = {
                "nodiac": _encode(tok, _texts(name, [strip_vi_diacritics(t) for t in test_raw])),
                "teencode": _encode(tok, _texts(name, [apply_teencode(t) for t in test_raw])),
            }

        seg_cache: dict[int, str] = {}

        def _get_texts(indices) -> list[str]:
            missing = [int(i) for i in indices if int(i) not in seg_cache]
            if missing:
                segs = _texts(name, [train_raw[i] for i in missing])
                for i, t in zip(missing, segs):
                    seg_cache[i] = t
            return [seg_cache[int(i)] for i in indices]

        n_train = prep.X_train.shape[0]
        mlp_cfg = runner.frozen()["mlp"]

        for s in todo:
            t0 = time.time()
            write = writes[s % len(writes)]
            rec = json.loads(write.read_text(encoding="utf-8"))
            w = writer.parse(rec["reply"], prep.vocab, data.SPECS[name].label_names)

            proba: dict[str, np.ndarray] = {}
            steps: dict[str, int] = {}
            rob_rows: list[dict] = []

            # 1. W@0 and W@b (exact T10 recipe)
            teacher = writer.build_model(w, s)
            proba["W0"] = torch.softmax(_logits(teacher, prep.X_test), dim=1).numpy()
            steps["W0"] = 0
            for b in BUDGETS:
                idx = runner.labelled(prep, b, s)
                mlp_b = writer.build_model(w, s)
                train(mlp_b, prep.X_train[idx], prep.y_train[idx], mlp_cfg, s)
                proba[f"W{b}"] = torch.softmax(_logits(mlp_b, prep.X_test), dim=1).numpy()
                steps[f"W{b}"] = 0

            # 2. E@b (exact T9/T10 recipe)
            for b in BUDGETS:
                idx = runner.labelled(prep, b, s)
                enc_l = _encode(tok, _get_texts(idx))
                y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                model = _load_cls(model_id, prep.n_classes, s)
                steps[f"E{b}"] = finetune(model, enc_l, y_l, s)
                proba[f"E{b}"] = _predict(model, test_enc, batch=256)
                if is_vi and b == 64:
                    m0 = evaluate(prep.y_test, proba["E64"])
                    rob_rows.append({"dataset": name, "arm": "E", "write": write.stem, "budget": "64", "seed": s,
                                     "perturb": "orig", "macro_f1": m0["macro_f1"], "accuracy": m0["accuracy"]})
                    for pname, penc in pert_encs.items():
                        mp = evaluate(prep.y_test, _predict(model, penc, batch=256))
                        rob_rows.append({"dataset": name, "arm": "E", "write": write.stem, "budget": "64", "seed": s,
                                         "perturb": pname, "macro_f1": mp["macro_f1"], "accuracy": mp["accuracy"]})
                del model
                torch.cuda.empty_cache()

            # 3. D@0 and D@b (exact T11 recipe)
            pool = np.random.default_rng(s).choice(n_train, min(POOL, n_train), replace=False)
            soft = torch.softmax(_logits(teacher, prep.X_train[pool]), dim=1)
            pool_enc = _encode(tok, _get_texts(pool))
            model = _load_cls(model_id, prep.n_classes, s)
            finetune(model, pool_enc, soft, s, steps=DISTIL_STEPS)
            proba["D0"] = _predict(model, test_enc, batch=256)
            steps["D0"] = DISTIL_STEPS
            if is_vi:
                m0 = evaluate(prep.y_test, proba["D0"])
                rob_rows.append({"dataset": name, "arm": "D", "write": write.stem, "budget": "0", "seed": s,
                                 "perturb": "orig", "macro_f1": m0["macro_f1"], "accuracy": m0["accuracy"]})
                for pname, penc in pert_encs.items():
                    mp = evaluate(prep.y_test, _predict(model, penc, batch=256))
                    rob_rows.append({"dataset": name, "arm": "D", "write": write.stem, "budget": "0", "seed": s,
                                     "perturb": pname, "macro_f1": mp["macro_f1"], "accuracy": mp["accuracy"]})

            state = {k: v.cpu() for k, v in model.state_dict().items()}
            for b in BUDGETS:
                idx = runner.labelled(prep, b, s)
                enc_l = _encode(tok, _get_texts(idx))
                y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                model.load_state_dict(state)
                steps[f"D{b}"] = DISTIL_STEPS + finetune(model, enc_l, y_l, s)
                proba[f"D{b}"] = _predict(model, test_enc, batch=256)
                if is_vi and b == 64:
                    m0 = evaluate(prep.y_test, proba["D64"])
                    rob_rows.append({"dataset": name, "arm": "D", "write": write.stem, "budget": "64", "seed": s,
                                     "perturb": "orig", "macro_f1": m0["macro_f1"], "accuracy": m0["accuracy"]})
                    for pname, penc in pert_encs.items():
                        mp = evaluate(prep.y_test, _predict(model, penc, batch=256))
                        rob_rows.append({"dataset": name, "arm": "D", "write": write.stem, "budget": "64", "seed": s,
                                         "perturb": pname, "macro_f1": mp["macro_f1"], "accuracy": mp["accuracy"]})
            del model
            torch.cuda.empty_cache()

            rows = []
            for key, p in proba.items():
                m = evaluate(prep.y_test, p)
                arm, budget = key[0], key[1:]
                rows.append({
                    "dataset": name,
                    "budget": budget,
                    "seed": s,
                    "write": write.stem,
                    "arm": arm,
                    "steps": steps[key],
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                })
            np.savez_compressed(proba_ext / f"{name}__{s}.npz", **{k: v.astype(np.float16) for k, v in proba.items()})
            pd.DataFrame(rows).to_csv(out_ext, mode="a", header=not out_ext.exists(), index=False)
            if rob_rows:
                pd.DataFrame(rob_rows).to_csv(out_rob, mode="a", header=not out_rob.exists(), index=False)
            summary = " ".join(
                f"{k}={evaluate(prep.y_test, proba[k])['macro_f1']:.3f}"
                for k in ("W0", "D0", "E16", "D16", "E64", "D64")
            )
            print(f"[T11-ext] {name} s={s} ({write.stem}, {time.time() - t0:.1f}s): {summary}", flush=True)


def run_phobert_seg(out_root: Path = data.ROOT) -> None:
    """Ablation: PhoBERT without pyvi word segmentation on vi_sms & vsfc_topic (seeds 0..5, b=16, 64)."""
    out_seg = out_root / "results" / "p4_phobert_seg.csv"
    out_seg.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out_seg) if out_seg.exists() else pd.DataFrame(columns=["dataset", "seed"])
    have = set(zip(done.dataset, done.seed.astype(int))) if len(done) else set()
    model_id = MODELS["vi"]
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    for name in ("vi_sms", "vsfc_topic"):
        todo = [s for s in range(6) if (name, s) not in have]
        if not todo:
            continue
        writes = write_files(name)
        split, prep = data.load(name, "official"), runner.prepare(name)
        train_raw = split.train["text"].tolist()
        test_enc = _encode(tok, split.test["text"].tolist())  # raw unsegmented text
        n_train = prep.X_train.shape[0]

        for s in todo:
            t0 = time.time()
            write = writes[s]
            rec = json.loads(write.read_text(encoding="utf-8"))
            w = writer.parse(rec["reply"], prep.vocab, data.SPECS[name].label_names)
            teacher = writer.build_model(w, s)

            rows = []
            # E_noseg at 16, 64
            for b in (16, 64):
                idx = runner.labelled(prep, b, s)
                enc_l = _encode(tok, [train_raw[i] for i in idx])
                y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                model = _load_cls(model_id, prep.n_classes, s)
                st = finetune(model, enc_l, y_l, s)
                m = evaluate(prep.y_test, _predict(model, test_enc, batch=256))
                rows.append({"dataset": name, "budget": str(b), "seed": s, "write": write.stem,
                             "arm": "E_noseg", "steps": st, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
                del model
                torch.cuda.empty_cache()

            # D_noseg at 0, 16, 64
            pool = np.random.default_rng(s).choice(n_train, min(POOL, n_train), replace=False)
            soft = torch.softmax(_logits(teacher, prep.X_train[pool]), dim=1)
            pool_enc = _encode(tok, [train_raw[i] for i in pool])
            model = _load_cls(model_id, prep.n_classes, s)
            finetune(model, pool_enc, soft, s, steps=DISTIL_STEPS)
            m0 = evaluate(prep.y_test, _predict(model, test_enc, batch=256))
            rows.append({"dataset": name, "budget": "0", "seed": s, "write": write.stem,
                         "arm": "D_noseg", "steps": DISTIL_STEPS, "macro_f1": m0["macro_f1"], "accuracy": m0["accuracy"]})
            state = {k: v.cpu() for k, v in model.state_dict().items()}
            for b in (16, 64):
                idx = runner.labelled(prep, b, s)
                enc_l = _encode(tok, [train_raw[i] for i in idx])
                y_l = torch.from_numpy(prep.y_train[idx].astype(np.int64))
                model.load_state_dict(state)
                st = DISTIL_STEPS + finetune(model, enc_l, y_l, s)
                mb = evaluate(prep.y_test, _predict(model, test_enc, batch=256))
                rows.append({"dataset": name, "budget": str(b), "seed": s, "write": write.stem,
                             "arm": "D_noseg", "steps": st, "macro_f1": mb["macro_f1"], "accuracy": mb["accuracy"]})
            del model
            torch.cuda.empty_cache()

            pd.DataFrame(rows).to_csv(out_seg, mode="a", header=not out_seg.exists(), index=False)
            summary = " ".join(f"{r['arm']}@{r['budget']}={r['macro_f1']:.3f}" for r in rows)
            print(f"[T15-seg] {name} s={s} ({time.time() - t0:.1f}s): {summary}", flush=True)


def main() -> None:
    runner.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(data.EVAL_DATASETS))
    ap.add_argument("--skip-seg", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=data.ROOT)
    a = ap.parse_args()
    run_ext(a.datasets, a.out_dir)
    if not a.skip_seg:
        run_phobert_seg(a.out_dir)


if __name__ == "__main__":
    main()
