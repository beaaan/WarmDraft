"""PREREG part 3, T11: BERT trained from the written model by distillation, then fine-tuned on labels.

Per (dataset, seed s), with the s-th accepted write (T10's pairing):
  W0  the written model with no label training: the teacher
  D0  the encoder after 250 steps on the teacher's soft labels over 4,000 unlabelled training texts
  D   D0 fine-tuned on b labels (T9 recipe), b = 16, 64, 256
One GPU job; the rows of a (dataset, seed) are appended to results/distill.csv together, so a stopped
grid resumes. Test probabilities go to runs/proba/distill/.

--shuffled (T12 control): the teacher is the write with its vocabulary columns shuffled within
document-frequency bins (`writer.shuffled`, seed s), b = 16, 64; results/distill_shuffled.csv.

Usage: python scripts/distill.py [--shuffled] [dataset ...]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from encoders import BUDGETS, MODELS, VIETNAMESE, _encode, _predict, _texts, finetune, load_model
from experiment import write_files
from hybrid import SEEDS, _logits
from warmdraft import data, runner, writer
from warmdraft.metrics import evaluate

POOL, DISTIL_STEPS = 4000, 250
SHUFFLED_BUDGETS = (16, 64)


def seed_rows(name: str, model_id: str, tok, train_text: list[str], prep, test_enc, write, seed: int,
              shuffled: bool, proba_dir) -> list[dict]:
    rec = json.loads(write.read_text(encoding="utf-8"))
    w = writer.parse(rec["reply"], prep.vocab, data.SPECS[name].label_names)
    teacher = writer.build_model(writer.shuffled(w, prep.vocab, seed) if shuffled else w, seed)
    n = prep.X_train.shape[0]
    pool = np.random.default_rng(seed).choice(n, min(POOL, n), replace=False)
    soft = torch.softmax(_logits(teacher, prep.X_train[pool]), dim=1)
    proba = {"W0": torch.softmax(_logits(teacher, prep.X_test), dim=1).numpy()}

    model = load_model(model_id, prep.n_classes, seed)
    finetune(model, _encode(tok, _texts(name, [train_text[i] for i in pool])), soft, seed, steps=DISTIL_STEPS)
    proba["D0"] = _predict(model, test_enc)
    state = {k: v.cpu() for k, v in model.state_dict().items()}  # .cpu() copies off the GPU
    steps = {"W0": 0, "D0": DISTIL_STEPS}
    for b in SHUFFLED_BUDGETS if shuffled else BUDGETS:
        idx = runner.labelled(prep, b, seed)
        model.load_state_dict(state)
        y = torch.from_numpy(prep.y_train[idx].astype(np.int64))
        steps[f"D{b}"] = DISTIL_STEPS + finetune(model, _encode(tok, _texts(name, [train_text[i] for i in idx])), y, seed)
        proba[f"D{b}"] = _predict(model, test_enc)
    del model
    torch.cuda.empty_cache()
    rows = []
    for key, p in proba.items():
        m = evaluate(prep.y_test, p)
        arm, budget = ("W", "0") if key == "W0" else ("D", key[1:])
        rows.append({"dataset": name, "budget": budget, "seed": seed, "write": write.stem, "arm": arm,
                     "steps": steps[key], "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
    np.savez_compressed(proba_dir / f"{name}__{seed}.npz", **{k: v.astype(np.float16) for k, v in proba.items()})
    return rows


def main(names: list[str], shuffled: bool) -> None:
    stem = "distill_shuffled" if shuffled else "distill"
    out, proba_dir = data.ROOT / "results" / f"{stem}.csv", data.ROOT / "runs" / "proba" / stem
    proba_dir.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["dataset", "seed"])
    have = set(zip(done.dataset, done.seed.astype(int)))
    for name in names:
        todo = [s for s in SEEDS if (name, s) not in have]
        if not todo:
            continue
        writes = write_files(name)
        model_id = MODELS["vi" if name in VIETNAMESE else "en"]
        split, prep = data.load(name, "official"), runner.prepare(name)
        tok = AutoTokenizer.from_pretrained(model_id)
        train_text = split.train["text"].tolist()
        test_enc = _encode(tok, _texts(name, split.test["text"].tolist()))
        for s in todo:
            rows = seed_rows(name, model_id, tok, train_text, prep, test_enc, writes[s], s, shuffled, proba_dir)
            print(name, s, " ".join(f"{r['arm']}{r['budget']}={r['macro_f1']:.4f}" for r in rows), flush=True)
            pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(data.EVAL_DATASETS))
    ap.add_argument("--shuffled", action="store_true", help="T12: shuffled-write teacher")
    a = ap.parse_args()
    main(a.datasets, a.shuffled)
