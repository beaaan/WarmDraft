"""Build and save the frozen split ID lists (run once; outputs are committed).

- en_sms/tune.json: fixed 80/20 train/dev split of UCI SMS Spam for hyperparameter tuning,
  grouped so exact and near duplicates never straddle train and dev.
- vi_sms/groups.json: near-duplicate (template) group of every VI SMS message.
- vi_sms/dedup_grouped.json: exact duplicates removed, then an 80/20 split stratified by
  label and grouped by template, so no template appears on both sides.
- vi_sms/heldout_batch.json: test = whole collection batches 2026-07-05 and 2026-07-18;
  train = all other rows minus any message sharing a template group with the test set.
- dbpedia14/official.json: seed-0 stratified cap of 8,000 train and 1,000 test rows per class.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from warmdraft import data
from warmdraft.dedup import exact_key, near_dup_groups

HELDOUT_BATCHES = ("2026-07-05", "2026-07-18")
SEED = 0


def save(name: str, scheme: str, payload: dict) -> None:
    out = data.SPLITS / name / f"{scheme}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    sizes = {k: len(v) for k, v in payload.items() if isinstance(v, list)}
    print(f"{name}/{scheme}: {sizes}")


def grouped_80_20(labels: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return next(cv.split(np.zeros(len(labels)), labels, groups))


def en_sms() -> None:
    frame = data._labelled_frame("en_sms", data.SPECS["en_sms"].files[0], "sms", "train")
    groups = near_dup_groups(frame["text"].tolist())
    tr, dev = grouped_80_20(frame["label"].to_numpy(), groups)
    save("en_sms", "tune", {"train": frame["id"].iloc[tr].tolist(), "test": frame["id"].iloc[dev].tolist()})


def vi_sms() -> None:
    full = data.vi_sms_frame()
    groups = near_dup_groups(full["text"].tolist())
    save("vi_sms", "groups", {"threshold": 0.85, "groups": dict(zip(full["id"], groups.tolist()))})

    # dedup_grouped: keep the first row of each exact-duplicate key, then a grouped 80/20 split.
    keep = ~full["text"].map(exact_key).duplicated()
    kept = full[keep].reset_index(drop=True)
    tr, te = grouped_80_20(kept["label"].to_numpy(), groups[keep.to_numpy()])
    save("vi_sms", "dedup_grouped", {"train": kept["id"].iloc[tr].tolist(), "test": kept["id"].iloc[te].tolist(),
                                     "dropped_exact_duplicates": full["id"][~keep].tolist()})

    # heldout_batch: whole batches as test; drop train rows whose template also occurs in test.
    in_test = full["date"].isin(pd.to_datetime(list(HELDOUT_BATCHES))).to_numpy()
    test_groups = set(groups[in_test])
    leaky = ~in_test & np.isin(groups, list(test_groups))
    save("vi_sms", "heldout_batch", {"train": full["id"][~in_test & ~leaky].tolist(), "test": full["id"][in_test].tolist(),
                                     "test_batches": list(HELDOUT_BATCHES),
                                     "dropped_train_template_overlap": full["id"][leaky].tolist()})


def dbpedia14() -> None:
    name = "dbpedia14"
    data.download(name)
    rng = np.random.default_rng(SEED)
    ids = {}
    for side, file, cap in zip(("train", "test"), data.SPECS[name].files, (8000, 1000), strict=True):
        labels = pd.read_parquet(data.raw_path(name, file), columns=["label"])["label"].to_numpy()
        selected = [rng.choice(np.flatnonzero(labels == i), size=cap, replace=False)
                    for i in range(len(data.SPECS[name].label_names))]
        ids[side] = [f"{side}:{i}" for i in np.sort(np.concatenate(selected))]
    save(name, "official", ids)


if __name__ == "__main__":
    builders = {"en_sms": en_sms, "vi_sms": vi_sms, "dbpedia14": dbpedia14}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=builders, help="Build just this split (default: all)")
    name = parser.parse_args().dataset
    for build in ([builders[name]] if name else builders.values()):
        build()
