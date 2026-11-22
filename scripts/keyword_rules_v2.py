"""T13-v2 (turnkey): Matched-vocabulary LLM keyword rules with fixed tokenisation guidance & cost logging.

Closes review findings H1 & L2 once API calls are run:
  - Hands the LLM the EXACT same 2,000-term corpus vocabulary (`prep.vocab.terms`) that W@0 sees.
  - Fixes the prompt's tokenisation note so apostrophe-splitting (`don't -> don t`, PTB `n t`) is explicit.
  - Persists transcript tool-call audit notes (`--note`) and logs costs into `results/llm_costs_t13v2.csv`.

Stores replies under `keywords_v2/<dataset>/` so frozen T13 (`keywords/` and `results/keyword_rules.csv`)
is never modified.

Usage:
  uv run python scripts/keyword_rules_v2.py render
  uv run python scripts/keyword_rules_v2.py save <ds> <llm> <k> <reply> --agent ID [--cost USD] [--note NOTE]
  uv run python scripts/keyword_rules_v2.py score
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from warmdraft import data, keywords, runner
from warmdraft.metrics import evaluate

DIR = data.ROOT / "keywords_v2"
OUT = data.ROOT / "results" / "keyword_rules_v2.csv"
COSTS = data.ROOT / "results" / "llm_costs_t13v2.csv"

PROMPT_V2 = """You are writing keyword rules for a text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

{description}

Classes ({n_classes}): {class_list}

## Corpus vocabulary (2,000 unigrams and bigrams from unlabelled training texts, sorted by document frequency)

You may pick keywords from this vocabulary or write your own 1–{max_words}-word phrases. This is the exact same unlabelled vocabulary given to the weight-writing agent:

{vocab_block}

## How your rules are applied

- Texts are lowercased. Links become `<url>`, phone numbers `<phone>`, email addresses `<email>`, numbers `<num>`, and masked fields `<money>`, `<name>`, `<date>`, `<time>`, `<tb>`, `<qc>` and similar.
- **Tokenisation note:** Punctuation (including apostrophes) acts as a **token separator**, NOT silent deletion. For example, `"don't"` tokenises as two tokens `don t` (and Penn Treebank `"do n't"` as `do n t`), NOT `"dont"`. Write contractions with spaces (e.g. `"don t"`, `"can t"`, `"n t"`), matching the corpus vocabulary above.
- A keyword is 1 to {max_words} tokens (after the tokenisation above; phrases longer than {max_words} tokens are ignored). It matches a text when its tokens occur consecutively in that order.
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


def render_prompt_v2(name: str) -> str:
    spec = data.SPECS[name]
    prep = runner.prepare(name, "official")
    names = list(spec.label_names)
    vocab_block = ", ".join(prep.vocab.terms)
    return PROMPT_V2.format(
        description=spec.description,
        n_classes=len(names),
        class_list=", ".join(f"`{n}`" for n in names),
        vocab_block=vocab_block,
        max_words=keywords.MAX_WORDS,
        max_keywords=keywords.max_keywords(len(names)),
        example_class=json.dumps(names[0]),
        priority_example=json.dumps(names, ensure_ascii=False),
    )


def render() -> None:
    for name in data.EVAL_DATASETS:
        out = DIR / name / "prompt.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_prompt_v2(name), encoding="utf-8")
        print(name, "->", out)


def save(a) -> None:
    reply = Path(a.reply).read_text(encoding="utf-8")
    rec = {
        "dataset": a.dataset,
        "llm": a.llm,
        "k": a.k,
        "agent": a.agent,
        "transcript": f"history://{a.agent}",
        "saved": dt.datetime.now().isoformat(timespec="seconds"),
        "note": a.note,
        "cost_usd": a.cost,
        "reply": reply,
    }
    if a.reject:
        rec.update(status="rejected", reason=a.reject)
    else:
        try:
            rules = keywords.parse(reply, data.SPECS[a.dataset].label_names)
            rec.update(status="ok", n_keywords=sum(len(k) for k in rules.keywords))
        except keywords.RuleError as e:
            rec.update(status="rejected", reason=f"parse: {e}")
    out = DIR / a.dataset / f"{a.llm}_{a.k}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.cost is not None:
        crow = pd.DataFrame([{
            "dataset": a.dataset, "kind": "keywords_v2", "llm": a.llm, "k": a.k,
            "status": rec["status"], "cost_usd": a.cost, "agent": a.agent,
        }])
        crow.to_csv(COSTS, mode="a", header=not COSTS.exists(), index=False)
    print(out.relative_to(data.ROOT), rec["status"], rec.get("reason", rec.get("n_keywords")))


def score() -> None:
    rows = []
    for name in data.EVAL_DATASETS:
        spec, split = data.SPECS[name], data.load(name, "official")
        texts, y = split.test["text"].tolist(), runner.prepare(name).y_test
        for f in sorted(DIR.glob(f"{name}/*_[0-9]*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            if rec["status"] != "ok":
                continue
            rules = keywords.parse(rec["reply"], spec.label_names)
            pred = keywords.predict(rules, texts)
            m = evaluate(y, np.eye(len(spec.label_names))[pred])
            rows.append({
                "dataset": name, "write": f.stem, "llm": rec["llm"],
                "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "n_keywords": rec["n_keywords"],
            })
            print(name, f.stem, f"{m['macro_f1']:.4f}")
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("->", OUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("render")
    s = sub.add_parser("save")
    s.add_argument("dataset", choices=data.EVAL_DATASETS)
    s.add_argument("llm")
    s.add_argument("k", type=int)
    s.add_argument("reply")
    s.add_argument("--agent", required=True)
    s.add_argument("--cost", type=float, default=None)
    s.add_argument("--note", default="")
    s.add_argument("--reject", default=None)
    sub.add_parser("score")
    a = ap.parse_args()
    {"render": render, "save": lambda: save(a), "score": score}[a.cmd]()


if __name__ == "__main__":
    main()
