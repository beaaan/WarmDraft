"""Collect strictly isolated gemini-4-neon drafts for WarmDraft-VN Phase 5 (T17 & T18).

Runs in parallel waves:
  - Standard T17: 9 datasets x 3 drafts -> writes_p5/<dataset>/neon_{1,2,3}.json
  - Compositional T18: 5 datasets x 3 drafts -> writes_p5_comp/<dataset>/neon_comp_{1,2,3}.json

Each draft uses a fresh `isolated_neon_workflow_writer` agent (model="inherit" = gemini-4-neon)
given ONLY the verbatim prompt.md text. Replies are validated through `scripts/p5_save_write.py`
(`warmdraft.writer.parse`); schema violations are logged as `status="rejected"` and retried in a
fresh agent with a higher slot index (up to 2 retries per slot). Already-accepted slots are skipped.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(WORKSPACES[0])
ALL_DS = [
    "vi_sms", "vi_ocd", "sst2", "ag_news",
    "vsfc_topic", "vsmec", "vihsd", "banking77", "dbpedia14",
]
COMP_DS = ["vi_sms", "vi_ocd", "sst2", "vsmec", "vihsd"]


def accepted_count(out_dir: Path, ds: str, llm: str) -> int:
    d = out_dir / ds
    if not d.exists():
        return 0
    cnt = 0
    for f in sorted(d.glob(f"{llm}_*.json")):
        try:
            if json.loads(f.read_text(encoding="utf-8")).get("status") == "ok":
                cnt += 1
        except Exception:
            pass
    return cnt


def next_k(out_dir: Path, ds: str, llm: str) -> int:
    d = out_dir / ds
    if not d.exists():
        return 1
    used = []
    for f in d.glob(f"{llm}_*.json"):
        try:
            used.append(int(f.stem.rsplit("_", 1)[1]))
        except Exception:
            pass
    return (max(used) + 1) if used else 1


def validate_and_save(out_dir: Path, ds: str, llm: str, k: int, reply: str, note: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tf.write(reply)
        tmp_path = Path(tf.name)
    try:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        res = subprocess.run(
            [
                "uv", "run", "python", "scripts/p5_save_write.py",
                "save", str(out_dir), ds, llm, str(k), str(tmp_path),
                "--note", note,
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        msg = (res.stdout + " " + res.stderr).strip()
        return (res.returncode == 0), msg
    finally:
        tmp_path.unlink(missing_ok=True)


async def collect_slot(prompt_path: Path, out_dir: Path, ds: str, llm: str, slot_label: str) -> dict:
    prompt_text = prompt_path.read_text(encoding="utf-8")
    for attempt in range(1, 4):
        k = next_k(out_dir, ds, llm)
        role = f"{llm} {ds} ({slot_label}, try {attempt})"
        try:
            reply = await agent(
                prompt=prompt_text,
                schema={"type": "string"},
                role=role,
                type_name="isolated_neon_workflow_writer",
                model="inherit",
            )
        except Exception as e:
            log(f"[ERR] {role}: agent exception: {e}")
            continue

        ok, msg = validate_and_save(
            out_dir, ds, llm, k, str(reply),
            note=f"isolated gemini-4-neon workflow agent (0 workspace tools, slot {slot_label}, attempt {attempt})",
        )
        if ok:
            log(f"[OK] {ds}/{llm}_{k}: {msg}")
            return {"ds": ds, "llm": llm, "k": k, "ok": True, "msg": msg}
        else:
            log(f"[REJ] {ds}/{llm}_{k}: {msg}")
    return {"ds": ds, "llm": llm, "k": -1, "ok": False, "msg": "exhausted 3 attempts"}


mode = args.get("mode", "all")
summary = []

if mode in ("all", "std"):
    out_std = ROOT / "writes_p5"
    for wave in (1, 2, 3):
        phase(f"T17 Standard Neon Wave {wave}/3")
        jobs = [
            (ROOT / "writes" / ds / "prompt.md", out_std, ds, "neon", f"w{wave}")
            for ds in ALL_DS
            if accepted_count(out_std, ds, "neon") < wave
        ]
        if not jobs:
            log(f"Wave {wave} already complete.")
            continue
        res = await parallel(jobs, lambda j: collect_slot(*j))
        summary.extend(res)

if mode in ("all", "comp"):
    out_comp = ROOT / "writes_p5_comp"
    for wave in (1, 2, 3):
        phase(f"T18 Compositional Neon Wave {wave}/3")
        jobs = [
            (out_comp / ds / "prompt.md", out_comp, ds, "neon_comp", f"c{wave}")
            for ds in COMP_DS
            if accepted_count(out_comp, ds, "neon_comp") < wave
        ]
        if not jobs:
            log(f"Comp Wave {wave} already complete.")
            continue
        res = await parallel(jobs, lambda j: collect_slot(*j))
        summary.extend(res)

n_ok = sum(1 for r in summary if r["ok"])
n_fail = sum(1 for r in summary if not r["ok"])
print(f"DONE: ok={n_ok}, fail={n_fail}")
for ds in ALL_DS:
    print(f"  std  {ds:11s}: {accepted_count(ROOT / 'writes_p5', ds, 'neon')}/3")
for ds in COMP_DS:
    print(f"  comp {ds:11s}: {accepted_count(ROOT / 'writes_p5_comp', ds, 'neon_comp')}/3")
