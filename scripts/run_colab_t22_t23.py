import os
import subprocess
import sys
import time
from pathlib import Path

t0 = time.time()
proj = Path("/content/proj")
proj.mkdir(parents=True, exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/warmdraft_colab.tar.gz", "-C", str(proj)], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "pyvi", "jsonschema", "pyarrow", "scikit-learn"],
    check=True,
)

import torch
print(
    f"[COLAB] Python {sys.version.split()[0]} | GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB",
    flush=True,
)

# Pre-download HF models & pinned datasets so local_files_only=True succeeds cleanly
os.environ["HF_HUB_OFFLINE"] = "0"
from transformers import AutoModelForSequenceClassification, AutoTokenizer

for m in ["vinai/phobert-base-v2", "distilbert/distilbert-base-uncased"]:
    print(f"[COLAB] Caching {m}...", flush=True)
    AutoTokenizer.from_pretrained(m)
    AutoModelForSequenceClassification.from_pretrained(m)

sys.path.insert(0, str(proj / "src"))
from warmdraft import data

for ds in data.EVAL_DATASETS:
    data.download(ds)
print(f"[COLAB] Setup & downloads complete in {time.time() - t0:.1f}s", flush=True)

env = os.environ.copy()
env["HF_HUB_OFFLINE"] = "1"
env["PYTHONPATH"] = f"{proj}/src:{proj}/scripts"


def run_stream(cmd: list[str]) -> None:
    proc = subprocess.Popen(
        cmd, cwd=str(proj), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")


print("[COLAB] === Running T22 (Leak-Free VI SMS Distillation) ===", flush=True)
run_stream([sys.executable, str(proj / "scripts" / "p5_vi_sms_leakfree_distill.py")])

print("[COLAB] === Running T23 (Single-Family D_neon across 9 datasets) ===", flush=True)
run_stream([sys.executable, str(proj / "scripts" / "p5_distill_3fam.py"), "--arms", "neon"])

import pandas as pd
df22 = pd.read_csv(proj / "results" / "p5_vi_sms_leakfree_distill.csv")
df23 = pd.read_csv(proj / "results" / "p5_distill_3fam.csv")
n_neon = int((df23["arm"] == "D_neon").sum())
print(f"[COLAB] ALL DONE in {time.time() - t0:.1f}s! T22 rows={len(df22)}, T23 D_neon rows={n_neon}", flush=True)
(proj / "results" / "_COLAB_DONE.ok").write_text(f"T22={len(df22)} T23_neon={n_neon}\n", encoding="utf-8")
