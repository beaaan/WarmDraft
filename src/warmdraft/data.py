"""Dataset registry, pinned downloads and loaders.

Every dataset loads as a `Split`: a train pool and a test set, each a DataFrame with
columns `id` (stable string), `text` and `label` (int 0..C-1). Split membership for the
non-official schemes and the capped DBpedia split is stored as ID lists under data/splits/.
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
    revision: str  # pinned commit SHA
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
    "vsfc_topic": Spec(
        repo="uitnlp/vietnamese_students_feedback",
        revision="2d76906157232f87e9883fa37ebfc91ffdee1f83",
        files=("default/train/0000.parquet", "default/test/0000.parquet"),
        language="vi",
        label_names=("lecturer", "training_program", "facility", "others"),
        role="eval",
        description=(
            "Vietnamese student feedback about university courses. Class 'lecturer': the instructor or their "
            "teaching; 'training_program': course content, curriculum or course organisation; 'facility': "
            "classrooms, equipment or other physical resources; 'others': feedback outside these three topics."
        ),
    ),
    "vsmec": Spec(
        repo="ura-hcmut/UIT-VSMEC",
        revision="ab642b189eff31fdb781cca7c4c34dee3ee0f1de",
        files=("train.csv", "test.csv"),
        language="vi",
        label_names=("enjoyment", "sadness", "anger", "fear", "disgust", "surprise", "other"),
        role="eval",
        description=(
            "Vietnamese social media comments classified by the emotion expressed. 'enjoyment' means pleasure "
            "or amusement; 'sadness', sorrow or disappointment; 'anger', irritation or rage; 'fear', anxiety "
            "or alarm; 'disgust', revulsion or strong aversion; 'surprise', astonishment at the unexpected; "
            "'other', no identifiable emotion from these six."
        ),
    ),
    "vihsd": Spec(
        repo="ura-hcmut/UIT-ViHSD",
        revision="16c4f67cf509d4f9f36ca5b63c5503c7c8830557",
        files=("ViHSD_train.csv", "ViHSD_test.csv"),
        language="vi",
        label_names=("clean", "offensive", "hate"),
        role="eval",
        description=(
            "Vietnamese social media comments. Class 'clean': neither offensive nor hateful; 'offensive': "
            "insulting, abusive or profane language without a targeted hateful attack; 'hate': language that "
            "attacks or demeans a targeted person or group."
        ),
    ),
    "banking77": Spec(
        repo="PolyAI/banking77",
        revision="1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
        files=("data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"),
        language="en",
        label_names=(
            "activate_my_card", "age_limit", "apple_pay_or_google_pay", "atm_support", "automatic_top_up",
            "balance_not_updated_after_bank_transfer", "balance_not_updated_after_cheque_or_cash_deposit",
            "beneficiary_not_allowed", "cancel_transfer", "card_about_to_expire", "card_acceptance", "card_arrival",
            "card_delivery_estimate", "card_linking", "card_not_working", "card_payment_fee_charged",
            "card_payment_not_recognised", "card_payment_wrong_exchange_rate", "card_swallowed",
            "cash_withdrawal_charge", "cash_withdrawal_not_recognised", "change_pin", "compromised_card",
            "contactless_not_working", "country_support", "declined_card_payment", "declined_cash_withdrawal",
            "declined_transfer", "direct_debit_payment_not_recognised", "disposable_card_limits",
            "edit_personal_details", "exchange_charge", "exchange_rate", "exchange_via_app", "extra_charge_on_statement",
            "failed_transfer", "fiat_currency_support", "get_disposable_virtual_card", "get_physical_card",
            "getting_spare_card", "getting_virtual_card", "lost_or_stolen_card", "lost_or_stolen_phone",
            "order_physical_card", "passcode_forgotten", "pending_card_payment", "pending_cash_withdrawal",
            "pending_top_up", "pending_transfer", "pin_blocked", "receiving_money", "Refund_not_showing_up",
            "request_refund", "reverted_card_payment?", "supported_cards_and_currencies", "terminate_account",
            "top_up_by_bank_transfer_charge", "top_up_by_card_charge", "top_up_by_cash_or_cheque", "top_up_failed",
            "top_up_limits", "top_up_reverted", "topping_up_by_card", "transaction_charged_twice",
            "transfer_fee_charged", "transfer_into_account", "transfer_not_received_by_recipient", "transfer_timing",
            "unable_to_verify_identity", "verify_my_identity", "verify_source_of_funds", "verify_top_up",
            "virtual_card_not_working", "visa_or_mastercard", "why_verify_identity", "wrong_amount_of_cash_received",
            "wrong_exchange_rate_for_cash_withdrawal",
        ),
        role="eval",
        description=(
            "English customer-support messages sent to a digital bank's chat. The class names describe the "
            "customer's intent; choose the one that most specifically describes their request or problem."
        ),
    ),
    "dbpedia14": Spec(
        repo="fancyzhx/dbpedia_14",
        revision="9abd46cf7fc8b4c64290f26993c540b92aa145ac",
        files=("dbpedia_14/train-00000-of-00001.parquet", "dbpedia_14/test-00000-of-00001.parquet"),
        language="en",
        label_names=("company", "educational_institution", "artist", "athlete", "office_holder",
                     "mean_of_transportation", "building", "natural_place", "village", "animal",
                     "plant", "album", "film", "written_work"),
        role="eval",
        description=(
            "English encyclopedia titles and short descriptions. Classify the entity described: 'company' "
            "(business organisation), 'educational_institution' (school or university), 'artist' (creator or "
            "performer), 'athlete' (sportsperson), 'office_holder' (person holding public office), "
            "'mean_of_transportation' (vehicle or transport type), 'building' (constructed structure), "
            "'natural_place' (geographical feature), 'village' (settlement), 'animal' (animal species or "
            "taxon), 'plant' (plant species or taxon), 'album' (recorded music release), 'film' (motion "
            "picture), 'written_work' (book, publication or other literary work)."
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

EVAL_DATASETS = ("vi_sms", "vi_ocd", "sst2", "ag_news", "vsfc_topic", "vsmec", "vihsd", "banking77", "dbpedia14")
SCHEMES = {"vi_sms": ("official", "dedup_grouped", "heldout_batch")}

# Official two-file splits with row-number IDs: source text and label columns.
_OFFICIAL_COLUMNS = {
    "ag_news": ("text", "label"),
    "banking77": ("text", "label"),
    "vsfc_topic": ("sentence", "topic"),
    "vsmec": ("Sentence", "Emotion"),
    "vihsd": ("free_text", "label_id"),
}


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


def _row_ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}:{i}" for i in range(n)]


def _labelled_frame(name: str, file: str, text_col: str, prefix: str, label_col: str = "label") -> pd.DataFrame:
    df = _read(name, file)
    labels = df[label_col]
    if name == "vsmec":
        labels = labels.str.strip().str.lower().map({v: i for i, v in enumerate(SPECS[name].label_names)})
    return pd.DataFrame({"id": _row_ids(prefix, len(df)), "text": df[text_col], "label": labels.astype(int)})


def _dbpedia_split(name: str, scheme: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for prefix, file in zip(("train", "test"), SPECS[name].files, strict=True):
        df = _read(name, file)
        df["id"] = _row_ids(prefix, len(df))
        frames.append(df)
    train, test = _id_split(pd.concat(frames, ignore_index=True), name, scheme)
    for df in (train, test):
        df["text"] = (df.pop("title").str.strip() + ". " + df.pop("content").str.strip()).str.strip()
        df["label"] = df["label"].astype(int)
    return train[["id", "text", "label"]], test[["id", "text", "label"]]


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
        train = _labelled_frame(name, spec.files[0], "sentence", "train")
        test = _labelled_frame(name, spec.files[1], "sentence", "validation")
    elif name in _OFFICIAL_COLUMNS:
        text_col, label_col = _OFFICIAL_COLUMNS[name]
        train = _labelled_frame(name, spec.files[0], text_col, "train", label_col)
        test = _labelled_frame(name, spec.files[1], text_col, "test", label_col)
    elif name == "dbpedia14":
        train, test = _dbpedia_split(name, scheme)
    elif name == "en_sms":
        frame = _labelled_frame(name, spec.files[0], "sms", "train")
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
