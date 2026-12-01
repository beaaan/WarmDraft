"""WarmDraft demo: paste a text to compare LLM-written, random, and shuffled starts side by side,
inspect the named written units that fired, and see which written weights training kept or shifted.

Pick a dataset, one of its accepted LLM writes, and how many human labels the models train on
(0 = untrained starting points). All models train on CPU in <1 s on first use and are cached.
Zero live API calls.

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
from warmdraft.model import random_init, train

WRITES = data.ROOT / "writes"
BUDGETS = [0, 16, 64, 256]
WRONG6_VI_SMS = ("<url>", "tại <url>", "truy cap", "truy cập", "lh", "lh <num>")
REPAIR_MODES = ["None (unmodified draft)", "Zero <url> in W1", "Zero top-6 carrier terms in W1"]


def write_stems(name: str) -> list[str]:
    files = sorted(WRITES.glob(f"{name}/*_[0-9]*.json"))
    return [f.stem for f in files if json.loads(f.read_text(encoding="utf-8")).get("status") == "ok"]


def default_stem(name: str) -> str:
    stems = write_stems(name)
    if name == "vi_sms" and "opus_1" in stems:
        return "opus_1"
    return stems[0]


@cache
def prep(name: str):
    return runner.prepare(name)


@cache
def parsed_write(name: str, stem: str) -> writer.Written:
    p = prep(name)
    rec = json.loads((WRITES / name / f"{stem}.json").read_text(encoding="utf-8"))
    return writer.parse(rec["reply"], p.vocab, data.SPECS[name].label_names)


def _repair_terms(name: str, repair: str) -> tuple[str, ...]:
    if name != "vi_sms":
        return ()
    if repair == "Zero <url> in W1":
        return ("<url>",)
    if repair == "Zero top-6 carrier terms in W1":
        return WRONG6_VI_SMS
    return ()


@cache
def load_arm(name: str, stem: str, arm: str, budget: int, repair: str = "None (unmodified draft)"):
    """Build and optionally train one arm (written, random, shuffled) on seed 0."""
    p = prep(name)
    if arm == "random":
        m = random_init(len(p.vocab), p.n_classes, 0)
    else:
        w = parsed_write(name, stem)
        if arm == "shuffled":
            w = writer.shuffled(w, p.vocab, 0)
        m = writer.build_model(w, 0)
        if arm == "written":
            terms_to_zero = _repair_terms(name, repair)
            if terms_to_zero:
                with torch.no_grad():
                    for t in terms_to_zero:
                        if t in p.vocab.index:
                            m.hidden.weight[:, p.vocab.index[t]] = 0.0
    if budget:
        idx = runner.labelled(p, budget, 0)
        train(m, p.X_train[idx], p.y_train[idx], runner.frozen()["mlp"], 0)
    m.eval()
    return m


@cache
def examples(name: str, k: int = 4) -> list[str]:
    test = data.load(name, "official").test
    y = prep(name).y_test
    rng = np.random.default_rng(0)
    picks = [rng.choice(np.flatnonzero(y == c)) for c in rng.permutation(np.unique(y))[:k]]
    out = [test["text"].iloc[i][:320] for i in picks]
    # On VI SMS, prepend two genuine carrier/service ham messages whose zero-label predictions flip
    # from spam -> ham when toggling "Zero <url> in W1" (#1) or "Zero top-6 carrier terms in W1" (#2).
    if name == "vi_sms":
        ham_texts = test.loc[test["label"] == 0, "text"].tolist()
        url_flip = next(
            (t for t in ham_texts if len(t) <= 340 and "https://" in t.lower()
             and _probs(load_arm("vi_sms", "opus_1", "written", 0, REPAIR_MODES[0]),
                        torch.from_numpy(featurise([t], prep("vi_sms").vocab).toarray()))[1] > 0.5
             and _probs(load_arm("vi_sms", "opus_1", "written", 0, REPAIR_MODES[1]),
                        torch.from_numpy(featurise([t], prep("vi_sms").vocab).toarray()))[0] > 0.65),
            None,
        )
        top6_flip = next(
            (t for t in ham_texts if len(t) <= 340 and t.startswith("[TB]")
             and _probs(load_arm("vi_sms", "opus_1", "written", 0, REPAIR_MODES[0]),
                        torch.from_numpy(featurise([t], prep("vi_sms").vocab).toarray()))[1] > 0.8
             and _probs(load_arm("vi_sms", "opus_1", "written", 0, REPAIR_MODES[2]),
                        torch.from_numpy(featurise([t], prep("vi_sms").vocab).toarray()))[0] > 0.8),
            None,
        )
        presets = [t for t in (url_flip, top6_flip) if t]
        if presets:
            out = presets + [t for t in out if t not in presets][: max(0, k - len(presets))]
    return out


def _probs(m, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.softmax(m(x)[0], dim=0).numpy()


def predict(text: str, name: str, stem: str, budget: int, repair: str = "None (unmodified draft)"):
    if not text.strip():
        return {}, {}, {}, pd.DataFrame(), pd.DataFrame(), "Paste a text."
    b = int(budget)
    p = prep(name)
    w0 = parsed_write(name, stem)
    m_w = load_arm(name, stem, "written", b, repair)
    m_r = load_arm(name, stem, "random", b)
    m_s = load_arm(name, stem, "shuffled", b)
    x = torch.from_numpy(featurise([text], p.vocab).toarray())

    labels = data.SPECS[name].label_names
    pw, pr, ps = _probs(m_w, x), _probs(m_r, x), _probs(m_s, x)
    pred = int(pw.argmax())
    present = np.flatnonzero(x[0].numpy())

    with torch.no_grad():
        h = torch.relu(m_w.hidden(x))[0]
    W1, W2 = m_w.hidden.weight.detach().numpy(), m_w.out.weight.detach().numpy()
    W1_init = w0.W1

    unit_rows = []
    for j in np.flatnonzero(h.numpy() > 0):
        terms = sorted(present, key=lambda t: -abs(W1[j, t]))[:5]
        unit_rows.append({
            "unit": w0.unit_names[j] if j < len(w0.unit_names) else f"unit {j}",
            "activation": round(float(h[j]), 2),
            f"push toward '{labels[pred]}'": round(float(W2[pred, j] * h[j]), 2),
            "active terms (current weight; Δ vs 0-label draft)": ", ".join(
                f"{p.vocab.terms[t]} ({W1[j, t]:+.2f}; Δ{W1[j, t] - W1_init[j, t]:+.2f})"
                for t in terms if abs(W1[j, t]) > 0.05 or abs(W1_init[j, t]) > 0.05
            ),
        })
    units_df = (pd.DataFrame(unit_rows).sort_values(f"push toward '{labels[pred]}'", ascending=False, key=abs)
                if unit_rows else pd.DataFrame())

    # Show active written terms whose weight shifted most during supervised training or surgical edit
    shift_rows = []
    for t in present:
        j_best = int(np.argmax(np.abs(W1[:, t] - W1_init[:, t]) + 0.01 * np.abs(W1_init[:, t])))
        if abs(W1_init[j_best, t]) > 0.05 or abs(W1[j_best, t] - W1_init[j_best, t]) > 0.02:
            shift_rows.append({
                "term": p.vocab.terms[t],
                "unit": w0.unit_names[j_best] if j_best < len(w0.unit_names) else f"unit {j_best}",
                "draft weight (0 labels)": round(float(W1_init[j_best, t]), 3),
                f"current weight ({b} labels)": round(float(W1[j_best, t]), 3),
                "Δ": round(float(W1[j_best, t] - W1_init[j_best, t]), 3),
            })
    shift_df = (pd.DataFrame(shift_rows).sort_values("Δ", ascending=False, key=abs).head(10)
                if shift_rows else pd.DataFrame())

    repair_tag = f" · Diagnostic weight edit: `{repair}`" if _repair_terms(name, repair) else ""
    note = (f"**{len(present)}** terms matched the {len(p.vocab)}-term vocabulary. "
            f"Write `{stem}`, trained on **{b}** human labels (seed 0){repair_tag}. "
            f"Predicted: Written=`{labels[pred]}` · Random=`{labels[int(pr.argmax())]}` · Shuffled=`{labels[int(ps.argmax())]}`."
            if present.size else
            "None of the text's terms are in the vocabulary: predictions come from biases alone.")
    to_dict = lambda probs: {lab: float(v) for lab, v in zip(labels, probs)}
    return to_dict(pw), to_dict(pr), to_dict(ps), units_df, shift_df, note


def main() -> None:
    names = list(data.EVAL_DATASETS)
    default_ds = "vi_sms"
    init_stems = write_stems(default_ds)
    init_stem = default_stem(default_ds)
    init_exs = examples(default_ds)
    with gr.Blocks(title="WarmDraft") as demo:
        gr.Markdown(
            "# WarmDraft\nAn LLM writes the first-layer weights of a small bag-of-words MLP from a task "
            "description and unlabelled vocabulary (zero raw customer texts sent to external APIs). Compare **Written**, "
            "**Random**, and **Shuffled-words** starts side by side, change the label budget to inspect weight shifts, "
            "or toggle **direct $W_1$ causal weight diagnostics** on VI SMS carrier links."
        )
        with gr.Row():
            ds = gr.Dropdown(names, value=default_ds, label="Dataset")
            stem = gr.Dropdown(init_stems, value=init_stem, label="LLM write")
            budget = gr.Radio(BUDGETS, value=0, label="Human labels used for training")
        repair = gr.Radio(
            REPAIR_MODES,
            value=REPAIR_MODES[0],
            visible=(default_ds == "vi_sms"),
            label="Direct W1 diagnostic edit (VI SMS only: lifts official PR-AUC, lowers Macro-F1 — audit before pruning)",
        )
        text = gr.Textbox(lines=4, label="Text (try removing a cue like a URL/keyword or toggling W1 diagnostic edit above)",
                          value=init_exs[0])
        ex = gr.Dropdown(init_exs, label="Or pick a test example (VI SMS #1–#2 are genuine carrier/service ham presets for opus_1)",
                         value=None)
        go = gr.Button("Classify", variant="primary")
        note = gr.Markdown()
        with gr.Row():
            lbl_w = gr.Label(num_top_classes=5, label="LLM-written start")
            lbl_r = gr.Label(num_top_classes=5, label="Random start")
            lbl_s = gr.Label(num_top_classes=5, label="Shuffled-words control")
        units = gr.Dataframe(label="Written hidden units that fired")
        shifts = gr.Dataframe(label="Active terms: draft weights vs current weights (Δ)")

        outputs = [lbl_w, lbl_r, lbl_s, units, shifts, note]
        inputs = [text, ds, stem, budget, repair]

        def on_dataset(name):
            stems = write_stems(name)
            exs = examples(name)
            return (
                gr.Dropdown(choices=stems, value=default_stem(name)),
                gr.Dropdown(choices=exs, value=None),
                exs[0],
                gr.Radio(value=REPAIR_MODES[0], visible=(name == "vi_sms")),
            )

        ds.change(on_dataset, ds, [stem, ex, text, repair]).then(predict, inputs, outputs)
        ex.change(lambda e: e or gr.skip(), ex, text).then(predict, inputs, outputs)
        stem.change(predict, inputs, outputs)
        go.click(predict, inputs, outputs)
        text.submit(predict, inputs, outputs)
        repair.change(predict, inputs, outputs)
        budget.change(predict, inputs, outputs)
        demo.load(predict, inputs, outputs)
    demo.launch()


if __name__ == "__main__":
    main()
