"""Phase 5 helper: render compositional prompts and validate/save isolated gemini-4-neon writes.

Keeps historical writes/ 100% untouched:
  - Standard gemini-4-neon writes -> writes_p5/<dataset>/neon_<k>.json
  - Compositional gemini-4-neon writes -> writes_p5_comp/<dataset>/neon_comp_<k>.json

Usage:
  uv run python scripts/p5_save_write.py render-comp
  uv run python scripts/p5_save_write.py save <out_dir> <dataset> <llm> <k> <reply_file> --note TEXT [--reject REASON]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from warmdraft import data, writer
from warmdraft.features import fit_vocab
from warmdraft.model import HIDDEN

COMP_DATASETS = ("vi_sms", "vi_ocd", "sst2", "vsmec", "vihsd")
PROMPT_COMP = (Path(writer.__file__).parent / "prompt_comp.md").read_text(encoding="utf-8")


def render_comp_prompt(dataset: str) -> str:
    spec = data.SPECS[dataset]
    vocab = fit_vocab(data.vocab_pool(dataset))
    names = list(spec.label_names)
    class_list = ", ".join(f"`{n}`" for n in names)
    return PROMPT_COMP.format(
        description=spec.description,
        class_list=class_list,
        vocab_size=len(vocab),
        bias_example=json.dumps({n: 0.0 for n in names}),
        weights_example=json.dumps({n: [0.0] * HIDDEN for n in names}),
        vocab="\n".join(vocab.terms),
    )


def cmd_render_comp() -> None:
    base = data.ROOT / "writes_p5_comp"
    for ds in COMP_DATASETS:
        p = base / ds / "prompt.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        txt = render_comp_prompt(ds)
        p.write_text(txt, encoding="utf-8")
        print(f"rendered {p} ({len(txt)} chars)")


def cmd_save(a: argparse.Namespace) -> None:
    reply = Path(a.reply_file).read_text(encoding="utf-8")
    rec = {
        "dataset": a.dataset,
        "llm": a.llm,
        "k": a.k,
        "saved": dt.datetime.now().isoformat(timespec="seconds"),
        "note": a.note,
        "reply": reply,
    }
    ok = False
    if a.reject:
        rec.update(status="rejected", reason=a.reject)
    else:
        vocab = fit_vocab(data.vocab_pool(a.dataset))
        try:
            w = writer.parse(reply, vocab, data.SPECS[a.dataset].label_names)
            rec.update(
                status="ok",
                unit_names=w.unit_names,
                n_written=w.n_written,
                n_unknown_terms=len(w.unknown_terms),
                unknown_terms=w.unknown_terms[:50],
                terms_touched=int((w.W1 != 0).any(0).sum()),
                mean_abs_weight=float(np.abs(w.W1[w.W1 != 0]).mean()) if w.n_written else 0.0,
                n_neg_bias_units=int((w.b1 <= -0.4).sum()),
                n_neg_weights=int((w.W1 < 0).sum()),
            )
            ok = True
        except writer.WriteError as e:
            rec.update(status="rejected", reason=f"parse: {e}")

    out = Path(a.out_dir) / a.dataset / f"{a.llm}_{a.k}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {k: rec.get(k) for k in ("status", "reason", "n_written", "n_unknown_terms", "terms_touched", "n_neg_bias_units", "n_neg_weights")}
    print(f"{out}: {json.dumps(summary, ensure_ascii=False)}")
    if not ok:
        sys.exit(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("render-comp")
    sp = sub.add_parser("save")
    sp.add_argument("out_dir")
    sp.add_argument("dataset", choices=data.EVAL_DATASETS)
    sp.add_argument("llm")
    sp.add_argument("k", type=int)
    sp.add_argument("reply_file")
    sp.add_argument("--note", default="isolated gemini-4-neon workflow agent (0 workspace tools)")
    sp.add_argument("--reject", default=None)
    a = ap.parse_args()
    if a.cmd == "render-comp":
        cmd_render_comp()
    else:
        cmd_save(a)


if __name__ == "__main__":
    main()
