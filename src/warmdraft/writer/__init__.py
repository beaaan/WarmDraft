"""LLM weight writer: prompt rendering, parsing/validation, and the written starting points.

A write is the LLM's JSON reply. With at most 16 classes it follows schema.json (16 named
hidden units plus a written output layer). With more classes it follows schema_per_class.json:
one hidden unit per class and a fixed output layer, PER_CLASS_OUT x identity (docs/PREREG.md,
extension). `parse` turns a reply into dense arrays aligned with the vocabulary; `build_model`
turns those into a BowMLP starting point. The control arms (frequency-binned shuffle,
sign-only) are transforms of a parsed write.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema
import numpy as np
import torch

from ..data import Spec
from ..features import Vocab
from ..model import HIDDEN, BowMLP
from ..text import ngrams

_HERE = Path(__file__).parent
SCHEMA = json.loads((_HERE / "schema.json").read_text(encoding="utf-8"))
PROMPT = (_HERE / "prompt.md").read_text(encoding="utf-8")
SCHEMA_PER_CLASS = json.loads((_HERE / "schema_per_class.json").read_text(encoding="utf-8"))
PROMPT_PER_CLASS = (_HERE / "prompt_per_class.md").read_text(encoding="utf-8")
PER_CLASS_OUT = 2.0  # fixed output weight of unit c on class c in the per-class protocol
NOISE_SCALE = 0.1  # unwritten first-layer weights: 0.1 x PyTorch's default init, seeded


def per_class(n_classes: int) -> bool:
    return n_classes > HIDDEN


def render_prompt(spec: Spec, vocab: Vocab) -> str:
    names = list(spec.label_names)
    class_list = ", ".join(f"`{n}`" for n in names)
    if per_class(len(names)):
        return PROMPT_PER_CLASS.format(
            description=spec.description, n_classes=len(names), class_list=class_list,
            vocab_size=len(vocab), example_class=json.dumps(names[0]), vocab="\n".join(vocab.terms),
        )
    return PROMPT.format(
        description=spec.description,
        class_list=class_list,
        vocab_size=len(vocab),
        bias_example=json.dumps({n: 0.0 for n in names}),
        weights_example=json.dumps({n: [0.0] * HIDDEN for n in names}),
        vocab="\n".join(vocab.terms),
    )


@dataclass
class Written:
    W1: np.ndarray  # (H, V)
    b1: np.ndarray  # (H,)
    W2: np.ndarray  # (C, H)
    b2: np.ndarray  # (C,)
    unit_names: list[str]
    unknown_terms: list[str] = field(default_factory=list)

    @property
    def n_written(self) -> int:
        return int(np.count_nonzero(self.W1))


class WriteError(ValueError):
    pass


def extract_json(reply: str) -> dict:
    """The JSON object in a reply, tolerating a ```json fence or surrounding prose."""
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", reply, re.S)
    body = fenced.group(1) if fenced else reply[reply.find("{") : reply.rfind("}") + 1]
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise WriteError(f"reply is not valid JSON: {e}") from e


def _validate(obj: dict, schema: dict) -> None:
    try:
        jsonschema.validate(obj, schema)
    except jsonschema.ValidationError as e:
        raise WriteError(f"schema violation at {list(e.absolute_path)}: {e.message}") from e


def _fill(units: list[dict], vocab: Vocab) -> tuple[np.ndarray, list[str]]:
    """First-layer matrix from a list of {"weights": {term: w}} units; unknown terms are collected."""
    W1 = np.zeros((len(units), len(vocab)), dtype=np.float32)
    unknown: list[str] = []
    for j, unit in enumerate(units):
        for term, w in unit["weights"].items():
            i = vocab.index.get(term.strip().lower())
            if i is None:
                unknown.append(term)
            else:
                W1[j, i] = w
    return W1, unknown


def parse(reply: str, vocab: Vocab, label_names: tuple[str, ...]) -> Written:
    obj = extract_json(reply)
    if per_class(len(label_names)):
        _validate(obj, SCHEMA_PER_CLASS)
        got = obj["class_units"]
        if set(got) != set(label_names):
            missing, extra = sorted(set(label_names) - set(got)), sorted(set(got) - set(label_names))
            raise WriteError(f"class_units keys differ: missing {missing[:5]}, extra {extra[:5]}")
        units = [got[c] for c in label_names]
        W1, unknown = _fill(units, vocab)
        C = len(label_names)
        return Written(
            W1=W1,
            b1=np.array([u["bias"] for u in units], dtype=np.float32),
            W2=(PER_CLASS_OUT * np.eye(C)).astype(np.float32),
            b2=np.zeros(C, dtype=np.float32),
            unit_names=list(label_names),
            unknown_terms=unknown,
        )
    _validate(obj, SCHEMA)
    out = obj["output"]
    for part in ("bias", "weights"):
        if set(out[part]) != set(label_names):
            raise WriteError(f"output.{part} classes {sorted(out[part])} != {sorted(label_names)}")
    W1, unknown = _fill(obj["hidden_units"], vocab)
    return Written(
        W1=W1,
        b1=np.array([u["bias"] for u in obj["hidden_units"]], dtype=np.float32),
        W2=np.array([out["weights"][c] for c in label_names], dtype=np.float32),
        b2=np.array([out["bias"][c] for c in label_names], dtype=np.float32),
        unit_names=[u["name"] for u in obj["hidden_units"]],
        unknown_terms=unknown,
    )


def build_model(w: Written, seed: int) -> BowMLP:
    """Written weights where given; unwritten first-layer weights get small seeded noise so they still train."""
    torch.manual_seed(seed)
    model = BowMLP(w.W1.shape[1], w.W2.shape[0], hidden=w.W1.shape[0])
    with torch.no_grad():
        noise = model.hidden.weight * NOISE_SCALE
        written = torch.from_numpy(w.W1)
        model.hidden.weight.copy_(torch.where(written != 0, written, noise))
        model.hidden.bias.copy_(torch.from_numpy(w.b1))
        model.out.weight.copy_(torch.from_numpy(w.W2))
        model.out.bias.copy_(torch.from_numpy(w.b2))
    return model


def shuffled(w: Written, vocab: Vocab, seed: int, n_bins: int = 10) -> Written:
    """Control: permute vocabulary columns of W1 within document-frequency bins.

    Keeps the scale, sparsity and per-unit weight distribution, and roughly how common the
    weighted words are, but breaks which word carries which weight.
    """
    rng = np.random.default_rng(seed)
    df = np.asarray(vocab.df)
    edges = np.quantile(df, np.linspace(0, 1, n_bins + 1)[1:-1])
    bins = np.digitize(df, edges)
    perm = np.arange(len(df))
    for b in np.unique(bins):
        members = np.flatnonzero(bins == b)
        perm[members] = rng.permutation(members)
    return Written(w.W1[:, perm].copy(), w.b1.copy(), w.W2.copy(), w.b2.copy(), list(w.unit_names))


def sign_only(w: Written) -> Written:
    """Control: every written first-layer weight replaced by sign x (mean absolute written weight)."""
    nz = w.W1 != 0
    scale = np.abs(w.W1[nz]).mean() if nz.any() else 0.0
    return Written((np.sign(w.W1) * scale).astype(np.float32), w.b1.copy(), w.W2.copy(), w.b2.copy(), list(w.unit_names))


NAME_WEIGHT = 2.0  # class-name control (PREREG part 3, T2)


def name_init(label_names: tuple[str, ...], vocab: Vocab, hidden: int) -> Written:
    """Control: unit c weights NAME_WEIGHT on the in-vocabulary unigrams and bigrams of class c's name.

    Output layer NAME_WEIGHT x identity on the class units, all biases 0. No LLM is involved, so
    this is what a free rule built from the class names alone gives.
    """
    C, index = len(label_names), vocab.index
    W1 = np.zeros((hidden, len(vocab)), dtype=np.float32)
    for c, name in enumerate(label_names):
        for g in ngrams(name.replace("_", " ")):
            if g in index:
                W1[c, index[g]] = NAME_WEIGHT
    W2 = np.zeros((C, hidden), dtype=np.float32)
    W2[np.arange(C), np.arange(C)] = NAME_WEIGHT
    return Written(W1, np.zeros(hidden, np.float32), W2, np.zeros(C, np.float32), list(label_names) + [""] * (hidden - C))
