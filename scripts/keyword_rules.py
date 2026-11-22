"""PREREG part 3, T13: LLM-written keyword rules, the brief's simplest alternative to writing weights.

  render                       write keywords/<dataset>/prompt.md for every evaluation dataset
  save <ds> <llm> <k> <reply> --agent ID [--reject REASON]
                               validate a reply and store keywords/<ds>/<llm>_<k>.json
  score                        apply every accepted rule set to the official test split
                               -> results/keyword_rules.csv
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

DIR = data.ROOT / "keywords"
OUT = data.ROOT / "results" / "keyword_rules.csv"


def render() -> None:
    for name in data.EVAL_DATASETS:
        out = DIR / name / "prompt.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(keywords.render_prompt(data.SPECS[name]), encoding="utf-8")
        print(name, "->", out)


def save(a) -> None:
    reply = Path(a.reply).read_text(encoding="utf-8")
    rec = {"dataset": a.dataset, "llm": a.llm, "k": a.k, "agent": a.agent, "transcript": f"history://{a.agent}",
           "saved": dt.datetime.now().isoformat(timespec="seconds"), "note": a.note, "reply": reply}
    if a.reject:
        rec.update(status="rejected", reason=a.reject)
    else:
        try:
            rules = keywords.parse(reply, data.SPECS[a.dataset].label_names)
            rec.update(status="ok", n_keywords=sum(len(k) for k in rules.keywords))
        except keywords.RuleError as e:
            rec.update(status="rejected", reason=f"parse: {e}")
    out = DIR / a.dataset / f"{a.llm}_{a.k}.json"
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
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
            rows.append({"dataset": name, "write": f.stem, "llm": rec["llm"], "macro_f1": m["macro_f1"],
                         "accuracy": m["accuracy"], "n_keywords": rec["n_keywords"]})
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
    s.add_argument("--note", default="")
    s.add_argument("--reject", default=None)
    sub.add_parser("score")
    a = ap.parse_args()
    {"render": lambda: render(), "save": lambda: save(a), "score": lambda: score()}[a.cmd]()


if __name__ == "__main__":
    main()
