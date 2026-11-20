"""LLM labelling batches for strategies C (pool labelling) and D (direct classification).

  python scripts/llm_batches.py make [dataset ...]
      Samples (seed 0) 500 shared-train-pool texts per dataset -> 2 label batches of 250, and
      200 test texts per target -> 1 direct batch. Writes prompts to runs/llm_batches/ (they
      contain dataset text, so they are not committed) and ID manifests to llm/<target>/.

  python scripts/llm_batches.py save <target> <kind> <k> <llm> <reply_file> --agent <id> [--reject REASON]
      Validates a reply (every key present, every value a class name) and stores labels by ID
      in llm/<target>/<kind>_<k>_<llm>.json.

Batch names: <target> is a dataset name, or "vi_sms__heldout_batch" for that split's direct batch.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from warmdraft import data

OUT = data.ROOT / "llm"
PROMPTS = data.ROOT / "runs" / "llm_batches"
TEMPLATE = (data.ROOT / "src" / "warmdraft" / "writer" / "label_prompt.md").read_text(encoding="utf-8")
POOL, POOL_BATCH, DIRECT = 500, 250, 200
DIRECT_TARGETS = [("vi_sms", "official"), ("vi_sms", "heldout_batch"), ("vi_ocd", "official"),
                  ("sst2", "official"), ("ag_news", "official"), ("vsfc_topic", "official"), ("vsmec", "official"),
                  ("vihsd", "official"), ("banking77", "official"), ("dbpedia14", "official")]


def target_name(name: str, scheme: str) -> str:
    return name if scheme == "official" else f"{name}__{scheme}"


def render(name: str, texts: list[str]) -> str:
    spec = data.SPECS[name]
    items = "\n".join(f"t{i + 1:03d}: {' '.join(t.split())}" for i, t in enumerate(texts))
    return TEMPLATE.format(description=spec.description, class_list=", ".join(f"`{c}`" for c in spec.label_names),
                           n=len(texts), first_class=spec.label_names[0], last_class=spec.label_names[-1], items=items)


def write_batch(target: str, name: str, kind: str, k: int, ids: list[str], texts: list[str]) -> None:
    (OUT / target).mkdir(parents=True, exist_ok=True)
    (PROMPTS / target).mkdir(parents=True, exist_ok=True)
    (OUT / target / f"{kind}_{k}.ids.json").write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    (PROMPTS / target / f"{kind}_{k}.md").write_text(render(name, texts), encoding="utf-8")
    print(f"{target}/{kind}_{k}: {len(ids)} texts")


def make(names: list[str]) -> None:
    # Samples stay in random order: the source files are grouped by label (VI SMS by collection
    # batch), and keeping file order would let the LLM read the class off the position.
    for name in names:
        pool = data.shared_pool(name)
        pick = np.random.default_rng(0).choice(len(pool), size=min(POOL, len(pool)), replace=False)
        sample = pool.iloc[pick]
        for k, start in enumerate(range(0, len(sample), POOL_BATCH), 1):
            part = sample.iloc[start : start + POOL_BATCH]
            write_batch(name, name, "label", k, part["id"].tolist(), part["text"].tolist())
    for name, scheme in (t for t in DIRECT_TARGETS if t[0] in names):
        test = data.load(name, scheme).test
        pick = np.random.default_rng(0).choice(len(test), size=min(DIRECT, len(test)), replace=False)
        part = test.iloc[pick]
        write_batch(target_name(name, scheme), name, "direct", 1, part["id"].tolist(), part["text"].tolist())


def extract(reply: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", reply, re.S)
    body = fenced.group(1) if fenced else reply[reply.find("{") : reply.rfind("}") + 1]
    return json.loads(body)


def save(a) -> None:
    name = a.target.split("__")[0]
    labels = data.SPECS[name].label_names
    ids = json.loads((OUT / a.target / f"{a.kind}_{a.k}.ids.json").read_text(encoding="utf-8"))
    reply = Path(a.reply_file).read_text(encoding="utf-8")
    rec = {"target": a.target, "kind": a.kind, "k": a.k, "llm": a.llm, "agent": a.agent,
           "transcript": f"history://{a.agent}", "n": len(ids)}
    if a.reject:
        rec.update(status="rejected", reason=a.reject)
    else:
        try:
            obj = extract(reply)
            keys = [f"t{i + 1:03d}" for i in range(len(ids))]
            missing = [k for k in keys if k not in obj]
            bad = {k: v for k, v in obj.items() if v not in labels}
            if missing or bad:
                raise ValueError(f"missing keys {missing[:5]} ({len(missing)}), invalid labels {list(bad.items())[:5]} ({len(bad)})")
            rec.update(status="ok", labels={i: labels.index(obj[k]) for i, k in zip(ids, keys)})
        except (ValueError, json.JSONDecodeError) as e:
            rec.update(status="rejected", reason=str(e), reply=reply)
    out = OUT / a.target / f"{a.kind}_{a.k}_{a.llm}.json"
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out.relative_to(data.ROOT), rec["status"], rec.get("reason", ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("datasets", nargs="*", help="default: every evaluation dataset")
    s = sub.add_parser("save")
    for arg in ("target", "kind"):
        s.add_argument(arg)
    s.add_argument("k", type=int)
    s.add_argument("llm")
    s.add_argument("reply_file")
    s.add_argument("--agent", required=True)
    s.add_argument("--reject", default=None)
    a = ap.parse_args()
    make(a.datasets or list(data.EVAL_DATASETS)) if a.cmd == "make" else save(a)


if __name__ == "__main__":
    main()
