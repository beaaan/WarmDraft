"""Shared Vietnamese test-time perturbations and small-sample statistical helpers for Part 4."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from scipy import stats

# Preserve special placeholder/brand tokens such as [TB], [QC], [NUMBER], <url>, URLs.
_KEEP_RE = re.compile(r"(\[[A-Za-z_]+\]|<\w+>|https?://\S+|www\.\S+)", re.I)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

# Deterministic Vietnamese SMS/social-media teencode substitutions (lowercased full-word match).
TEENCODE_MAP: dict[str, str] = {
    "không": "ko",
    "khong": "ko",
    "được": "dc",
    "duoc": "dc",
    "biết": "bik",
    "biet": "bik",
    "người": "ng",
    "nguoi": "ng",
    "nhưng": "nhg",
    "nhung": "nhg",
    "với": "vs",
    "voi": "vs",
    "nhiều": "nhiu",
    "nhieu": "nhiu",
    "rồi": "r",
    "roi": "r",
    "mình": "mk",
    "minh": "mk",
    "bạn": "bn",
    "ban": "bn",
    "gì": "j",
    "vậy": "z",
    "vay": "z",
    "tiền": "tien",
    "nhắn": "nt",
    "điện": "dt",
    "thầy": "thay",
    "giảng": "giang",
    "quá": "wa",
    "lắm": "lm",
    "chưa": "ch",
    "thích": "thk",
    "buồn": "bun",
    "tuyệt": "tuyet",
}


def strip_vi_diacritics(text: str) -> str:
    """Strip Vietnamese tone/vowel diacritics (including đ -> d), preserving [MASK]/<tag>/URLs."""
    parts = _KEEP_RE.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        s = part.replace("đ", "d").replace("Đ", "D")
        s = unicodedata.normalize("NFKD", s)
        out.append("".join(ch for ch in s if unicodedata.category(ch) != "Mn"))
    return "".join(out)


def apply_teencode(text: str) -> str:
    """Deterministic Vietnamese SMS slang substitution + 50% alternating word diacritic strip."""
    parts = _KEEP_RE.split(text)
    out = []
    word_idx = 0
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue

        def _rep(m: re.Match[str]) -> str:
            nonlocal word_idx
            w = m.group(0)
            lw = unicodedata.normalize("NFC", w).lower()
            idx = word_idx
            word_idx += 1
            if lw in TEENCODE_MAP:
                return TEENCODE_MAP[lw]
            if idx % 2 == 0:
                return strip_vi_diacritics(w)
            return w

        out.append(_WORD_RE.sub(_rep, part))
    return "".join(out)


def paired_t_ci(diff: np.ndarray | list[float], alpha: float = 0.05) -> tuple[float, float, float, float]:
    """Exact paired two-sided Student-t 95% CI and p-value: returns (mean, lo, hi, pval)."""
    a = np.asarray(diff, dtype=np.float64)
    a = a[~np.isnan(a)]
    n = len(a)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    m = float(a.mean())
    if n == 1:
        return (m, m, m, float("nan"))
    sd = float(a.std(ddof=1))
    se = sd / np.sqrt(n)
    if se == 0.0:
        return (m, m, m, 0.0 if m != 0.0 else 1.0)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    pval = float(2.0 * stats.t.sf(abs(m / se), df=n - 1))
    return (m, m - t_crit * se, m + t_crit * se, pval)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values (preserving input order)."""
    m = len(pvals)
    order = np.argsort([1.0 if np.isnan(p) else p for p in pvals])
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        if np.isnan(p):
            adj[idx] = float("nan")
            continue
        val = min(1.0, (m - rank) * p)
        running = max(running, val)
        adj[idx] = running
    return adj


def fmt_t_ci(diff: np.ndarray | list[float]) -> str:
    m, lo, hi, p = paired_t_ci(diff)
    if np.isnan(m):
        return "—"
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{star} (p={p:.3g})"
