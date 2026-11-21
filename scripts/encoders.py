"""PREREG part 3, T9: few-shot fine-tuned encoders on the same label samples as every other arm.

DistilBERT (English) and PhoBERT-base-v2 (Vietnamese, pyvi word segmentation), fixed recipe:
AdamW lr 2e-5, weight decay 0.01, batch 16, fp16 autocast, linear decay with 10% warm-up,
max(20 epochs, 200 steps), final weights. One GPU job; results are appended to
results/encoders.csv after every run, so an interrupted grid resumes where it stopped.

Usage: python scripts/encoders.py [dataset ...]
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from warmdraft import data, runner
from warmdraft.metrics import evaluate

MODELS = {"en": "distilbert/distilbert-base-uncased", "vi": "vinai/phobert-base-v2"}
VIETNAMESE = {"vi_sms", "vi_ocd", "vsfc_topic", "vsmec", "vihsd"}
BUDGETS = (16, 64, 256)
SEEDS = range(5)
LR, WEIGHT_DECAY, BATCH, MAX_LEN, EPOCHS, MIN_STEPS, WARMUP = 2e-5, 0.01, 16, 128, 20, 200, 0.1
OUT = data.ROOT / "results" / "encoders.csv"
DEVICE = "cuda"


def _texts(name: str, texts: list[str]) -> list[str]:
    if name not in VIETNAMESE:
        return texts
    from pyvi import ViTokenizer

    return [ViTokenizer.tokenize(t) for t in texts]


def _encode(tok, texts: list[str]) -> dict[str, torch.Tensor]:
    return tok(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")


@torch.no_grad()
def _predict(model, enc: dict[str, torch.Tensor], prior: torch.Tensor | None = None, batch: int = 128) -> np.ndarray:
    """Test probabilities; `prior` (rows x classes logits) is added to the encoder's logits (T10 residual)."""
    model.eval()
    out = []
    for i in range(0, enc["input_ids"].shape[0], batch):
        part = {k: v[i : i + batch].to(DEVICE) for k, v in enc.items()}
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits = model(**part).logits.float()
        if prior is not None:
            logits = logits + prior[i : i + batch].to(DEVICE)
        out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out)


def load_model(model_id: str, n_classes: int, seed: int):
    torch.manual_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=n_classes).to(DEVICE)


def finetune(model, enc: dict[str, torch.Tensor], y: torch.Tensor, seed: int, prior: torch.Tensor | None = None,
             steps: int | None = None) -> int:
    """The fixed T9 recipe; returns the number of steps. `prior` logits are added as in `_predict`.

    `y` holds class indices, or class probabilities (float, rows x classes) for distillation (T11);
    `steps` overrides the T9 step count.
    """
    n = len(y)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = steps or max(EPOCHS * math.ceil(n / BATCH), MIN_STEPS)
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
        if prior is not None:
            logits = logits + prior[b].to(DEVICE)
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


def run(name: str, model_id: str, tok, train_text: list[str], prep, test_enc, budget: int, seed: int) -> dict:
    idx = runner.labelled(prep, budget, seed)
    enc = _encode(tok, _texts(name, [train_text[i] for i in idx]))
    y = torch.from_numpy(prep.y_train[idx].astype(np.int64))
    model = load_model(model_id, prep.n_classes, seed)
    steps = finetune(model, enc, y, seed)
    m = evaluate(prep.y_test, _predict(model, test_enc))
    del model
    torch.cuda.empty_cache()
    # Fixed columns so appended rows line up (binary tasks also get pr_auc etc. from evaluate; not needed here).
    return {"dataset": name, "scheme": "official", "model": model_id, "budget": str(budget), "seed": seed,
            "steps": steps, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}


def main(names: list[str]) -> None:
    done = pd.read_csv(OUT, dtype={"budget": str}) if OUT.exists() else pd.DataFrame(columns=["dataset", "budget", "seed"])
    have = set(zip(done.dataset, done.budget.astype(str), done.seed.astype(int)))
    for name in names:
        todo = [(b, s) for b in BUDGETS for s in SEEDS if (name, str(b), s) not in have]
        if not todo:
            continue
        model_id = MODELS["vi" if name in VIETNAMESE else "en"]
        split, prep = data.load(name, "official"), runner.prepare(name)
        tok = AutoTokenizer.from_pretrained(model_id)
        train_text = split.train["text"].tolist()
        test_enc = _encode(tok, _texts(name, split.test["text"].tolist()))
        for b, s in todo:
            row = run(name, model_id, tok, train_text, prep, test_enc, b, s)
            print(name, b, s, f"{row['macro_f1']:.4f}", flush=True)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or list(data.EVAL_DATASETS))
