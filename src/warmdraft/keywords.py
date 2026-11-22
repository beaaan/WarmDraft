"""LLM-written keyword rules: the brief's "simplest alternative to writing weights" (PREREG part 3, T13).

The LLM gets the same task description and class names as the weight writer, but no vocabulary
and no network: it lists keywords per class, a tie-break order and a default class. A text scores
one point per distinct keyword of a class that occurs in it (as consecutive tokens, after the
shared normalisation); the highest score wins, ties go to the earlier class in `priority`, and a
text with no match gets `default`.

Known limitations (logged in docs/PREREG.md after review; PROMPT and parse kept frozen so
results/keyword_rules.csv stays reproducible):
- PROMPT says "Punctuation is dropped", whereas `text.tokens()` splits on apostrophes ("don't" ->
  ["don", "t"]; SST-2 uses PTB "do n't" -> ["do", "n", "t"]). On Banking77 this caused 243 dead
  unspaced contraction keywords ("hasnt", "cant", ...) and 85 silently dropped >3-token phrases.
- Unlike the weight writer, this prompt omits the 2,000-term corpus vocabulary.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .data import Spec
from .text import tokens
from .writer import WriteError, extract_json

MAX_WORDS = 3


def max_keywords(n_classes: int) -> int:
    return 40 if n_classes <= 16 else 15


PROMPT = """You are writing keyword rules for a text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

{description}

Classes ({n_classes}): {class_list}

## How your rules are applied

- Texts are lowercased. Links become `<url>`, phone numbers `<phone>`, email addresses `<email>`, numbers `<num>`, and masked fields `<money>`, `<name>`, `<date>`, `<time>` and similar. Punctuation is dropped.
- A keyword is 1 to {max_words} words. It matches a text when its words occur in the text consecutively, in that order.
- Each class scores one point per distinct keyword of that class that matches. The text gets the class with the highest score.
- Ties go to whichever tied class comes first in your `priority` list. A text that matches no keyword gets your `default` class.
- No labelled examples are used, and the rules are not trained: they are the final classifier.

## Rules

- `keywords`: one entry per class, using exactly the class names above, each a list of 1 to {max_keywords} keywords.
- `priority`: every class exactly once.
- `default`: one class name.
- Reply with one JSON object and nothing else, in this shape:

```json
{{"keywords": {{{example_class}: ["keyword", "two words"]}}, "priority": {priority_example}, "default": {example_class}}}
```
"""


def render_prompt(spec: Spec) -> str:
    names = list(spec.label_names)
    return PROMPT.format(description=spec.description, n_classes=len(names),
                         class_list=", ".join(f"`{n}`" for n in names), max_words=MAX_WORDS,
                         max_keywords=max_keywords(len(names)), example_class=json.dumps(names[0]),
                         priority_example=json.dumps(names, ensure_ascii=False))


class RuleError(ValueError):
    pass


@dataclass
class Rules:
    keywords: list[list[tuple[str, ...]]]  # per class, token tuples
    priority: list[int]  # class indices, earliest wins ties
    default: int


def parse(reply: str, label_names: tuple[str, ...]) -> Rules:
    try:
        obj = extract_json(reply)
    except WriteError as e:
        raise RuleError(str(e)) from e
    names = list(label_names)
    kw = obj.get("keywords")
    if not isinstance(kw, dict) or set(kw) != set(names):
        raise RuleError("keywords must have exactly one entry per class")
    if sorted(obj.get("priority", [])) != sorted(names):
        raise RuleError("priority must list every class once")
    if obj.get("default") not in names:
        raise RuleError("default must be a class name")
    limit, out = max_keywords(len(names)), []
    for n in names:
        words = kw[n]
        if not isinstance(words, list) or not 1 <= len(words) <= limit or not all(isinstance(w, str) for w in words):
            raise RuleError(f"{n}: 1 to {limit} string keywords required")
        toks = {tuple(tokens(w)) for w in words}
        out.append([t for t in toks if 1 <= len(t) <= MAX_WORDS])
    return Rules(out, [names.index(n) for n in obj["priority"]], names.index(obj["default"]))


def predict(rules: Rules, texts: list[str]) -> np.ndarray:
    rank = np.empty(len(rules.priority), dtype=np.int64)
    rank[rules.priority] = np.arange(len(rules.priority))
    pred = np.empty(len(texts), dtype=np.int64)
    for i, text in enumerate(texts):
        toks = tokens(text)
        grams = {tuple(toks[j : j + k]) for k in range(1, MAX_WORDS + 1) for j in range(len(toks) - k + 1)}
        scores = np.array([sum(p in grams for p in ps) for ps in rules.keywords])
        if scores.max() == 0:
            pred[i] = rules.default
        else:
            tied = np.flatnonzero(scores == scores.max())
            pred[i] = tied[np.argmin(rank[tied])]
    return pred
