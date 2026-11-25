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
    f"[COLAB-T23] Python {sys.version.split()[0]} | GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB",
    flush=True,
)

os.environ["HF_HUB_OFFLINE"] = "0"
from transformers import AutoModelForSequenceClassification, AutoTokenizer

for m in ["vinai/phobert-base-v2", "distilbert/distilbert-base-uncased"]:
    print(f"[COLAB-T23] Caching {m}...", flush=True)
    AutoTokenizer.from_pretrained(m)
    AutoModelForSequenceClassification.from_pretrained(m)

sys.path.insert(0, str(proj / "src"))
from warmdraft import data

for ds in data.EVAL_DATASETS:
    data.download(ds)
print(f"[COLAB-T23] Setup complete in {time.time() - t0:.1f}s", flush=True)

env = os.environ.copy()
env["HF_HUB_OFFLINE"] = "1"
env["PYTHONPATH"] = f"{proj}/src:{proj}/scripts"

proc = subprocess.Popen(
    [sys.executable, str(proj / "scripts" / "p5_distill_3fam.py"), "--arms", "neon"],
    cwd=str(proj),
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"T23 failed rc={rc}")

import pandas as pd
df23 = pd.read_csv(proj / "results" / "p5_distill_3fam.csv")
n_neon = int((df23["arm"] == "D_neon").sum())
print(f"[COLAB-T23] ALL DONE in {time.time() - t0:.1f}s! D_neon rows={n_neon}", flush=True)
(proj / "results" / "_T23_DONE.ok").write_text(f"T23_neon={n_neon}\n", encoding="utf-8")
