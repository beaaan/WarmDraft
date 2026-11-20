"""Collect the real $ cost of every LLM agent run from the omp session logs.

Usage: python scripts/llm_costs.py <session_dir>
Reads <session_dir>/<AgentName>.jsonl for every Write* agent and every Label*/Direct* agent whose
name ends in S (the rerun on shuffled batches; the first, file-ordered run was discarded, see
docs/PREREG.md), sums `usage.cost.total` over all assistant turns, and writes results/llm_costs.csv.
The cost includes the agent harness (system prompt and tools), so it overstates a bare API
call; docs/PREREG.md accepts this bias against the LLM strategies.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

from warmdraft import data

NAME = re.compile(r"^(Write|(Label|Direct).*S$)")


def usage_records(obj):
    if isinstance(obj, dict):
        u = obj.get("usage")
        if isinstance(u, dict) and "cost" in u:
            yield obj.get("model"), u
            return
        for v in obj.values():
            yield from usage_records(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from usage_records(v)


def agent_cost(path: Path) -> dict:
    usd = tokens_in = tokens_out = 0
    model = None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for m, u in usage_records(obj):
            usd += u["cost"]["total"]
            tokens_in += u.get("input", 0) + u.get("cacheRead", 0) + u.get("cacheWrite", 0)
            tokens_out += u.get("output", 0)
            model = m or model
    return {"agent": path.stem, "model": model, "usd": usd, "tokens_in": tokens_in, "tokens_out": tokens_out}


def main(session_dir: str) -> None:
    rows = [agent_cost(p) for p in sorted(Path(session_dir).glob("*.jsonl")) if NAME.match(p.stem)]
    new = pd.DataFrame(rows)
    out = data.ROOT / "results" / "llm_costs.csv"
    if out.exists():  # keep agents from earlier sessions, refresh the ones seen now
        old = pd.read_csv(out)
        new = pd.concat([old[~old.agent.isin(new.agent)], new], ignore_index=True)
    new.sort_values("agent").to_csv(out, index=False)
    print(new.groupby("model")["usd"].agg(["count", "sum", "mean"]).round(4))
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1])
