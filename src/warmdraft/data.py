"""Dataset registry, pinned downloads and loaders.

Every dataset loads as a `Split`: a train pool and a test set, each a DataFrame with
columns `id` (stable string), `text` and `label` (int 0..C-1). Split membership for the
non-official schemes is stored as ID lists under data/splits/, never as text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"


@dataclass(frozen=True)
class Spec:
    repo: str
    revision: str  # pinned commit sha, recorded 2026-11-20
    files: tuple[str, ...]
    language: str
    label_names: tuple[str, ...]
    role: str  # "eval" or "tune"
    description: str  # class definitions handed to the LLM writer (no dataset name)


SPECS: dict[str, Spec] = {
    "vi_sms": Spec(
        repo="trannguyenthaituan/vietnamese_sms_dataset",
        revision="a90e2bd7e8df2376939658075ba8094dcee488ad",
        files=("full_dataset.csv", "train.csv", "test.csv"),
        language="vi",
        label_names=("ham", "spam_or_scam"),
        role="eval",
        description=(
            "Vietnamese SMS messages received on mobile phones. Class 'ham': legitimate messages, including "
            "OTP codes, bank and carrier notifications, and lawful advertising. Class 'spam_or_scam': unsolicited "
            "spam or fraud attempts, e.g. impersonating banks, police or carriers, fake prizes, suspicious links, "
            "loan or job scams."
        ),
    ),
    "vi_ocd": Spec(
        repo="tarudesu/ViOCD",
        revision="25e1851683ebc407d28e5a2d514b7ae0eadd4e4b",
        files=("train.csv", "val.csv", "test.csv"),
        language="vi",
        label_names=("non_complaint", "complaint"),
        role="eval",
        description=(
            "Vietnamese customer reviews of products and apps from e-commerce sites (phones, apps, fashion, "
            "cosmetics). Class 'complaint': the review reports a problem, defect, bad service or unmet expectation, "
            "even if it also praises something. Class 'non_complaint': the review reports no problem."
        ),
    ),
    "sst2": Spec(
        repo="stanfordnlp/sst2",
        revision="8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
        files=("data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"),
        language="en",
        label_names=("negative", "positive"),
        role="eval",
        description=(
            "English sentences and phrases taken from movie reviews. Class 'negative': the text expresses a "
            "negative opinion of the film. Class 'positive': the text expresses a positive opinion."
        ),
    ),
    "ag_news": Spec(
        repo="fancyzhx/ag_news",
        revision="eb185aade064a813bc0b7f42de02595523103ca4",
        files=("data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"),
        language="en",
        label_names=("world", "sports", "business", "sci_tech"),
        role="eval",
        description=(
            "English news articles (title and first sentences). Classes: 'world' (international affairs, "
            "politics, conflicts), 'sports', 'business' (companies, markets, economy), 'sci_tech' (science, "
            "technology, internet, computing)."
        ),
    ),
    "en_sms": Spec(
        repo="ucirvine/sms_spam",
        revision="cae486f927c250fe1d4a5b55f11357964ed1646c",
        files=("plain_text/train-00000-of-00001.parquet",),
        language="en",
        label_names=("ham", "spam"),
        role="tune",
        description=(
            "English SMS messages. Class 'ham': ordinary personal or legitimate messages. Class 'spam': "
            "unsolicited advertising, prize offers, premium-rate services or scams."
        ),
    ),
}

EVAL_DATASETS = ("vi_sms", "vi_ocd", "sst2", "ag_news")
SCHEMES = {"vi_sms": ("official", "dedup_grouped", "heldout_batch")}


def raw_path(name: str, file: str) -> Path:
    return RAW / name / file


def download(name: str) -> None:
    spec = SPECS[name]
    for f in spec.files:
        if not raw_path(name, f).exists():
            hf_hub_download(spec.repo, f, repo_type="dataset", revision=spec.revision, local_dir=RAW / name)


def _read(name: str, file: str) -> pd.DataFrame:
    download(name)
    p = raw_path(name, file)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, keep_default_na=False, encoding="utf-8-sig")


@dataclass
class Split:
    name: str
    scheme: str
    train: pd.DataFrame
    test: pd.DataFrame
    spec: Spec

    @property
    def n_classes(self) -> int:
        return len(self.spec.label_names)


def vi_sms_frame() -> pd.DataFrame:
    """The full VI SMS set (message_id, date, text, label) with each row's official split assigned.

    The official train/test CSVs carry no IDs, so rows are matched back to full_dataset.csv by
    (message, label) as a multiset, in file order.
    """
    full = _read("vi_sms", "full_dataset.csv").rename(columns={"message": "text", "message_id": "id"})
    full["label"] = full["label"].astype(int)
    full["date"] = pd.to_datetime(full["date"].str.strip(), format="%d/%m/%Y", errors="coerce")
    pools: dict[tuple[str, int], list[int]] = {}
    for i, (t, y) in enumerate(zip(full["text"], full["label"])):
        pools.setdefault((t, y), []).append(i)
    official = pd.Series(pd.NA, index=full.index, dtype="string")
    for split in ("train", "test"):
        off = _read("vi_sms", f"{split}.csv")
        for t, y in zip(off["message"], off["label"].astype(int)):
            official.iloc[pools[(t, y)].pop(0)] = split
    if official.isna().any():
        raise ValueError(f"{int(official.isna().sum())} vi_sms rows not matched to an official split")
    full["official"] = official
    return full


def _vi_ocd_frame(file: str) -> pd.DataFrame:
    df = _read("vi_ocd", file)
    split = file.removesuffix(".csv")
    return pd.DataFrame({
        "id": [f"{split}:{i}" for i in range(len(df))],
        "text": df["review"],
        "label": df["label"].astype(float).astype(int),
        "domain": df["domain"],
    })


def _parquet_frame(name: str, file: str, text_col: str, prefix: str) -> pd.DataFrame:
    df = _read(name, file)
    return pd.DataFrame({"id": [f"{prefix}:{i}" for i in range(len(df))], "text": df[text_col], "label": df["label"].astype(int)})


def _id_split(frame: pd.DataFrame, name: str, scheme: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = json.loads((SPLITS / name / f"{scheme}.json").read_text(encoding="utf-8"))
    idx = frame.set_index("id")
    return idx.loc[ids["train"]].reset_index(), idx.loc[ids["test"]].reset_index()


def load(name: str, scheme: str = "official") -> Split:
    spec = SPECS[name]
    if name == "vi_sms":
        full = vi_sms_frame()
        if scheme == "official":
            train, test = full[full.official == "train"], full[full.official == "test"]
        else:
            train, test = _id_split(full, name, scheme)
    elif name == "vi_ocd":
        # val.csv is never used: no tuning happens on evaluation datasets.
        train, test = _vi_ocd_frame("train.csv"), _vi_ocd_frame("test.csv")
    elif name == "sst2":
        # Test labels are hidden on the Hub, so the validation split is our test set.
        train = _parquet_frame(name, spec.files[0], "sentence", "train")
        test = _parquet_frame(name, spec.files[1], "sentence", "validation")
    elif name == "ag_news":
        train = _parquet_frame(name, spec.files[0], "text", "train")
        test = _parquet_frame(name, spec.files[1], "text", "test")
    elif name == "en_sms":
        frame = _parquet_frame(name, spec.files[0], "sms", "train")
        train, test = _id_split(frame, name, "tune")  # test = fixed dev split used only for tuning
    else:
        raise KeyError(name)
    return Split(name, scheme, train.reset_index(drop=True), test.reset_index(drop=True), spec)


def shared_pool(name: str) -> pd.DataFrame:
    """Train rows (id, text) that are in the train pool under every split scheme of a dataset.

    For vi_sms that is the intersection of the three schemes' train sets, so anything built
    from it (vocabulary, LLM writes, the LLM-labelled pool) never touches any scheme's test set.
    """
    if name != "vi_sms":
        return load(name).train[["id", "text"]]
    splits = [load("vi_sms", s) for s in SCHEMES["vi_sms"]]
    common = set.intersection(*(set(s.train["id"]) for s in splits))
    train = splits[0].train
    return train.loc[train["id"].isin(common), ["id", "text"]].reset_index(drop=True)


def vocab_pool(name: str) -> list[str]:
    """Unlabelled text the vocabulary is fitted on (see shared_pool)."""
    return shared_pool(name)["text"].tolist()
