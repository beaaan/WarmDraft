"""PREREG part 3, T10: the written model combined with a fine-tuned encoder.

Per (dataset, budget, seed s), with the s-th accepted write:
  W  written MLP trained on the labels (frozen MLP recipe, as the `written` arm of `main`)
  E  encoder fine-tuned with the T9 recipe (`encoders.py`)
  F  fusion: mean of W's and E's test probabilities
  R  residual: encoder (final layer zero-initialised) fine-tuned with W's frozen logits added, so it starts at W
One GPU job; all four rows of a cell are appended to results/hybrid.csv together, so a stopped grid resumes.
Test probabilities go to runs/proba/hybrid/ for error analysis.

Usage: python scripts/hybrid.py [dataset ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from encoders import BUDGETS, MODELS, VIETNAMESE, _encode, _predict, _texts, finetune, load_model
from experiment import write_files
from warmdraft import data, runner, writer
from warmdraft.metrics import evaluate
from warmdraft.model import train

SEEDS = range(6)
OUT = data.ROOT / "results" / "hybrid.csv"
PROBA = data.ROOT / "runs" / "proba" / "hybrid"


@torch.no_grad()
def _logits(mlp, X, batch: int = 4096) -> torch.Tensor:
    mlp.eval()
    return torch.cat([mlp(torch.from_numpy(X[i : i + batch].toarray())) for i in range(0, X.shape[0], batch)])


def cell(name: str, model_id: str, tok, train_text: list[str], prep, test_enc, write: Path, budget: int, seed: int) -> list[dict]:
    idx = runner.labelled(prep, budget, seed)
    rec = json.loads(write.read_text(encoding="utf-8"))
    mlp = writer.build_model(writer.parse(rec["reply"], prep.vocab, data.SPECS[name].label_names), seed)
    train(mlp, prep.X_train[idx], prep.y_train[idx], runner.frozen()["mlp"], seed)
    prior_train, prior_test = _logits(mlp, prep.X_train[idx]), _logits(mlp, prep.X_test)

    enc = _encode(tok, _texts(name, [train_text[i] for i in idx]))
    y = torch.from_numpy(prep.y_train[idx].astype(np.int64))
    proba = {"W": torch.softmax(prior_test, dim=1).numpy()}
    steps = {"W": 0}
    for arm in ("E", "R"):
        model = load_model(model_id, prep.n_classes, seed)
        if arm == "R":
            head = getattr(model.classifier, "out_proj", model.classifier)
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
        prior = (prior_train, prior_test) if arm == "R" else (None, None)
        steps[arm] = finetune(model, enc, y, seed, prior=prior[0])
        proba[arm] = _predict(model, test_enc, prior=prior[1])
        del model
        torch.cuda.empty_cache()
    proba["F"] = (proba["W"] + proba["E"]) / 2
    steps["F"] = steps["E"]
    rows = []
    for arm in ("W", "E", "F", "R"):
        m = evaluate(prep.y_test, proba[arm])
        rows.append({"dataset": name, "budget": str(budget), "seed": seed, "write": write.stem, "arm": arm,
                     "steps": steps[arm], "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
    np.savez_compressed(PROBA / f"{name}__{budget}__{seed}.npz", **{k: v.astype(np.float16) for k, v in proba.items()})
    return rows


def main(names: list[str]) -> None:
    runner.single_thread()  # match experiment.py CPU BLAS determinism for arm W
    PROBA.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(OUT, dtype={"budget": str}) if OUT.exists() else pd.DataFrame(columns=["dataset", "budget", "seed"])
    have = set(zip(done.dataset, done.budget.astype(str), done.seed.astype(int)))
    for name in names:
        todo = [(b, s) for b in BUDGETS for s in SEEDS if (name, str(b), s) not in have]
        if not todo:
            continue
        writes = write_files(name)
        model_id = MODELS["vi" if name in VIETNAMESE else "en"]
        split, prep = data.load(name, "official"), runner.prepare(name)
        tok = AutoTokenizer.from_pretrained(model_id)
        train_text = split.train["text"].tolist()
        test_enc = _encode(tok, _texts(name, split.test["text"].tolist()))
        for b, s in todo:
            rows = cell(name, model_id, tok, train_text, prep, test_enc, writes[s], b, s)
            print(name, b, s, " ".join(f"{r['arm']}={r['macro_f1']:.4f}" for r in rows), flush=True)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or list(data.EVAL_DATASETS))
