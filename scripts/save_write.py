"""Validate an LLM writer reply and store it as writes/<dataset>/<llm>_<k>.json.

Usage: python scripts/save_write.py <dataset> <llm> <k> <reply_file> --agent <id> [--cost USD] [--note TEXT]
       [--reject REASON]

The record keeps the raw reply, the agent id (its transcript is history://<id>), the
validation result and coverage stats. Rejected writes are kept with status 'rejected' and
the reason, so discards are logged rather than silently dropped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from warmdraft import data, writer
from warmdraft.features import fit_vocab

WRITES = data.ROOT / "writes"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=data.EVAL_DATASETS)
    ap.add_argument("llm")
    ap.add_argument("k", type=int)
    ap.add_argument("reply_file")
    ap.add_argument("--agent", required=True)
    ap.add_argument("--cost", type=float, default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--reject", default=None, help="mark rejected (e.g. transcript shows tool use)")
    a = ap.parse_args()

    reply = Path(a.reply_file).read_text(encoding="utf-8")
    rec = {"dataset": a.dataset, "llm": a.llm, "k": a.k, "agent": a.agent, "transcript": f"history://{a.agent}",
           "saved": dt.datetime.now().isoformat(timespec="seconds"), "cost_usd": a.cost, "note": a.note, "reply": reply}
    if a.reject:
        rec.update(status="rejected", reason=a.reject)
    else:
        vocab = fit_vocab(data.vocab_pool(a.dataset))
        try:
            w = writer.parse(reply, vocab, data.SPECS[a.dataset].label_names)
            rec.update(status="ok", unit_names=w.unit_names, n_written=w.n_written,
                       n_unknown_terms=len(w.unknown_terms), unknown_terms=w.unknown_terms[:50],
                       terms_touched=int((w.W1 != 0).any(0).sum()),
                       mean_abs_weight=float(np.abs(w.W1[w.W1 != 0]).mean()) if w.n_written else 0.0)
        except writer.WriteError as e:
            rec.update(status="rejected", reason=f"parse: {e}")
    out = WRITES / a.dataset / f"{a.llm}_{a.k}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {k: rec.get(k) for k in ("status", "reason", "n_written", "n_unknown_terms", "terms_touched", "mean_abs_weight")}
    print(out.name, json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
