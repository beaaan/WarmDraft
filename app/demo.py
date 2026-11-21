"""WarmDraft demo: paste a text, get the written model's prediction and the written features that fired.

Pick a dataset, one of its accepted LLM writes, and how many human labels the model is trained on
(0 = the LLM-written weights as they are). Models train on first use (seconds on CPU) and are cached.

Run: uv run python app/demo.py
"""

from __future__ import annotations

import json
from functools import cache

import gradio as gr
import numpy as np
import pandas as pd
import torch

from warmdraft import data, runner, writer
from warmdraft.features import featurise
from warmdraft.model import train

WRITES = data.ROOT / "writes"
BUDGETS = [0, 16, 64, 256]


def write_stems(name: str) -> list[str]:
    files = sorted(WRITES.glob(f"{name}/*_[0-9]*.json"))
    return [f.stem for f in files if json.loads(f.read_text(encoding="utf-8")).get("status") == "ok"]


@cache
def prep(name: str):
    return runner.prepare(name)


@cache
def model(name: str, stem: str, budget: int):
    p = prep(name)
    rec = json.loads((WRITES / name / f"{stem}.json").read_text(encoding="utf-8"))
    w = writer.parse(rec["reply"], p.vocab, data.SPECS[name].label_names)
    m = writer.build_model(w, 0)
    if budget:
        idx = runner.labelled(p, budget, 0)
        train(m, p.X_train[idx], p.y_train[idx], runner.frozen()["mlp"], 0)
    m.eval()
    return m, w.unit_names


def examples(name: str, k: int = 4) -> list[str]:
    test = data.load(name, "official").test
    y = prep(name).y_test
    rng = np.random.default_rng(0)
    picks = [rng.choice(np.flatnonzero(y == c)) for c in rng.permutation(np.unique(y))[:k]]
    return [test["text"].iloc[i][:300] for i in picks]


def predict(text: str, name: str, stem: str, budget: int):
    if not text.strip():
        return {}, pd.DataFrame(), "Paste a text."
    p = prep(name)
    m, unit_names = model(name, stem, int(budget))
    x = torch.from_numpy(featurise([text], p.vocab).toarray())
    with torch.no_grad():
        h = torch.relu(m.hidden(x))[0]
        probs = torch.softmax(m.out(h), dim=0).numpy()
    labels = data.SPECS[name].label_names
    pred = int(probs.argmax())
    present = np.flatnonzero(x[0].numpy())
    W1, W2 = m.hidden.weight.detach().numpy(), m.out.weight.detach().numpy()
    rows = []
    for j in np.flatnonzero(h.numpy() > 0):
        terms = sorted(present, key=lambda t: -abs(W1[j, t]))[:5]
        rows.append({"unit": unit_names[j] if j < len(unit_names) else f"unit {j}", "activation": round(float(h[j]), 2),
                     f"push toward '{labels[pred]}'": round(float(W2[pred, j] * h[j]), 2),
                     "terms in the text (weight)": ", ".join(f"{p.vocab.terms[t]} ({W1[j, t]:+.2f})" for t in terms
                                                             if abs(W1[j, t]) > 0.05)})
    table = pd.DataFrame(rows).sort_values(f"push toward '{labels[pred]}'", ascending=False, key=abs) if rows else pd.DataFrame()
    note = (f"{len(present)} of the text's terms are in the {len(p.vocab)}-term vocabulary. "
            f"Model: write `{stem}`, trained on {budget} labels." if present.size else
            "None of the text's terms are in the vocabulary: the prediction comes from the biases alone.")
    return {lab: float(pr) for lab, pr in zip(labels, probs)}, table, note


def main() -> None:
    names = list(data.EVAL_DATASETS)
    with gr.Blocks(title="WarmDraft") as demo:
        gr.Markdown("# WarmDraft\nAn LLM wrote the first-layer weights of this bag-of-words classifier from a description "
                    "of the task; it is then trained on a few human labels. Each hidden unit is a cue the LLM named.")
        with gr.Row():
            ds = gr.Dropdown(names, value="ag_news", label="Dataset")
            stem = gr.Dropdown(write_stems("ag_news"), value=write_stems("ag_news")[0], label="LLM write")
            budget = gr.Radio(BUDGETS, value=0, label="Human labels used for training")
        text = gr.Textbox(lines=4, label="Text", value=examples("ag_news")[0])
        ex = gr.Dropdown(examples("ag_news"), label="Or pick a test example", value=None)
        go = gr.Button("Classify")
        label = gr.Label(num_top_classes=5, label="Prediction")
        note = gr.Markdown()
        units = gr.Dataframe(label="Written units that fired")

        def on_dataset(name):
            stems = write_stems(name)
            exs = examples(name)
            return gr.Dropdown(choices=stems, value=stems[0]), gr.Dropdown(choices=exs, value=None), exs[0]

        ds.change(on_dataset, ds, [stem, ex, text])
        ex.change(lambda e: e or gr.skip(), ex, text)
        go.click(predict, [text, ds, stem, budget], [label, units, note])
        text.submit(predict, [text, ds, stem, budget], [label, units, note])
    demo.launch()


if __name__ == "__main__":
    main()
