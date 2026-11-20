"""LLM weight writer: prompt rendering, parsing/validation, and the written starting points.

A write is the LLM's JSON reply (see schema.json). `parse` turns it into dense arrays
aligned with the vocabulary; `build_model` turns those arrays into a BowMLP starting point.
The control arms (frequency-binned shuffle, sign-only) are transforms of a parsed write.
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

_HERE = Path(__file__).parent
SCHEMA = json.loads((_HERE / "schema.json").read_text(encoding="utf-8"))
PROMPT = (_HERE / "prompt.md").read_text(encoding="utf-8")
NOISE_SCALE = 0.1  # unwritten first-layer weights: 0.1 x PyTorch's default init, seeded


def render_prompt(spec: Spec, vocab: Vocab) -> str:
    names = list(spec.label_names)
    return PROMPT.format(
        description=spec.description,
        class_list=", ".join(f"`{n}`" for n in names),
        vocab_size=len(vocab),
        bias_example=json.dumps({n: 0.0 for n in names}),
        weights_example=json.dumps({n: [0.0] * HIDDEN for n in names}),
        vocab="\n".join(vocab.terms),
    )


@dataclass
class Written:
    W1: np.ndarray  # (HIDDEN, V)
    b1: np.ndarray  # (HIDDEN,)
    W2: np.ndarray  # (C, HIDDEN)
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


def parse(reply: str, vocab: Vocab, label_names: tuple[str, ...]) -> Written:
    obj = extract_json(reply)
    try:
        jsonschema.validate(obj, SCHEMA)
    except jsonschema.ValidationError as e:
        raise WriteError(f"schema violation at {list(e.absolute_path)}: {e.message}") from e
    out = obj["output"]
    for part in ("bias", "weights"):
        if set(out[part]) != set(label_names):
            raise WriteError(f"output.{part} classes {sorted(out[part])} != {sorted(label_names)}")

    index = vocab.index
    W1 = np.zeros((HIDDEN, len(vocab)), dtype=np.float32)
    unknown: list[str] = []
    for j, unit in enumerate(obj["hidden_units"]):
        for term, w in unit["weights"].items():
            i = index.get(term.strip().lower())
            if i is None:
                unknown.append(term)
            else:
                W1[j, i] = w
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
    model = BowMLP(w.W1.shape[1], w.W2.shape[0])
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
