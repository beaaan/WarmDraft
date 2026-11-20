"""PREREG part 3, T6: is the written network more than an additive keyword table?

For each accepted write and weight-noise seed, with no training: f(x) are the written model's
logits, and K(x) = f(0) + sum_j x_j [f(e_j) - f(0)] is the additive table with exactly the same
response to every single vocabulary feature. Records test macro-F1 of argmax f and argmax K.
Writes results/p3_keyword.csv; scripts/prospective.py scores it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from warmdraft import data, runner, writer

DATASETS = ("banking77", "dbpedia14", "vihsd", "vsfc_topic", "vsmec")
SEEDS = range(20, 40)


def _f1(y: np.ndarray, logits: np.ndarray, C: int) -> float:
    return f1_score(y, logits.argmax(1), average="macro", labels=list(range(C)), zero_division=0)


@torch.no_grad()
def probe(prep, w: writer.Written, seed: int) -> tuple[float, float]:
    model = writer.build_model(w, seed).eval()
    V, C = len(prep.vocab), prep.n_classes
    f0 = model(torch.zeros(1, V)).numpy()
    delta = model(torch.eye(V)).numpy() - f0  # (V, C) response to each single feature
    full = np.concatenate([model(torch.from_numpy(prep.X_test[i : i + 4096].toarray())).numpy()
                           for i in range(0, prep.X_test.shape[0], 4096)])
    additive = f0 + prep.X_test @ delta
    return _f1(prep.y_test, full, C), _f1(prep.y_test, np.asarray(additive), C)


def main() -> None:
    import experiment  # scripts/ is on sys.path when run as a script

    runner.single_thread()
    rows = []
    for name in DATASETS:
        prep = runner.prepare(name)
        for f in experiment.write_files(name):
            w = experiment._written(str(f), prep)
            for s in SEEDS:
                f1_f, f1_k = probe(prep, w, s)
                rows.append({"dataset": name, "write": f.stem, "seed": s, "f1_network": f1_f, "f1_additive": f1_k})
        print(name, "done")
    out = data.ROOT / "results" / "p3_keyword.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
