"""Text normalisation and tokenisation shared by every model and audit.

Vietnamese is tokenised into syllables (whitespace units), English into words.
Both keep Unicode letters, so Vietnamese diacritics survive.
"""

from __future__ import annotations

import re
import unicodedata

_URL = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:vn|com|net|org|io|me|ly|xyz|top|cc)(?:/\S*)?\b", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\w)")
_MASK = re.compile(r"\[([A-Za-z_]+)\]")  # PII masks in the VI SMS set: [MONEY], [NAME], [TB], ...
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_TOKEN = re.compile(r"<\w+>|\w+")

# Special tokens produced by normalise(); each is one token for the vocabulary.
SPECIAL = ("<url>", "<email>", "<phone>", "<num>")


def normalise(text: str) -> str:
    """NFC, lowercase, and collapse URLs / emails / phones / numbers / PII masks to placeholder tokens."""
    t = unicodedata.normalize("NFC", text).lower()
    t = _URL.sub(" <url> ", t)
    t = _EMAIL.sub(" <email> ", t)
    t = _PHONE.sub(" <phone> ", t)
    t = _MASK.sub(lambda m: f" <{m.group(1).lower()}> ", t)
    t = _NUM.sub(" <num> ", t)
    return t


def tokens(text: str) -> list[str]:
    """Unigram tokens of an already-normalised or raw text."""
    return _TOKEN.findall(normalise(text))


def ngrams(text: str) -> list[str]:
    """Unigrams plus adjacent bigrams (joined with a space), the feature units of the BoW model."""
    toks = tokens(text)
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]


_VI_DIACRITIC = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]")


def has_vi_diacritics(text: str) -> bool:
    return bool(_VI_DIACRITIC.search(unicodedata.normalize("NFC", text).lower()))
