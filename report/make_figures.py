"""Generate every figure for the WarmDraft paper and defense slides.

7 paper figures (4 main + 3 appendix) and 11 slide figures, each written as
.pdf + .svg, straight from the repository's datasets, neuron JSONs and result
CSVs. No result value is hardcoded.

Design rules:
  - Every figure is drawn at its final physical size and included at 1:1
    (paper: 7.17 in = IEEEtran \\textwidth; slides: 5.83 in = beamer
    \\textwidth), so the point sizes below are the sizes on the page.
  - Layout is explicit, in inches (no bbox_inches="tight"), so the saved size
    never drifts and LaTeX never rescales the type. The four main-paper figure
    heights are budgeted against the 6-page main body: making one taller moves
    the page breaks.
  - Hue names who wrote the prior: teal = Neon, blue = Opus+Astra, gray = no
    prior (random init / plain fine-tuning). Amber and purple mark the other
    pretrained baselines (MLM, E5); vermilion marks spam and losses.
    Line style names the deployment path: solid = distilled on GPU,
    dotted = BoW on CPU, dashed = label-only baseline.
  - Every series also differs by marker and dash, so no reading depends on
    hue alone (the hues that share a chart pass an all-pairs CVD check).
  - Legends sit in a header band above each panel, never on top of data.

Run: uv run python report/make_figures.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from scipy import stats

from warmdraft import data, features

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WRITES = ROOT / "writes"
LLM_DIR = ROOT / "llm"
REPORTS = ROOT / "reports"
OUT = pathlib.Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
PAPER_W = 516 / 72      # IEEEtran two-column \textwidth (516 pt), inches
SLIDE_W = 5.83          # beamer 16:9 \textwidth with 6 mm margins, inches

INK = "#1A2433"         # titles, emphasised values
TEXT = "#3B4656"        # axis labels, tick labels, body annotations
MUTED = "#6B7686"       # secondary notes
GRID = "#E8EBEF"        # hairline gridlines
SPINE = "#AEB6C2"       # axis lines
BAND = "#F3F5F8"        # neutral highlight band behind rows / regimes

BLUE = "#2468B4"        # Opus+Astra written prior; ham
BLUE_LIGHT = "#A9C7EA"
BLUE_DARK = "#17467C"
TEAL = "#0F9A7B"        # Neon written prior
TEAL_LIGHT = "#9ED9C9"
TEAL_DARK = "#0A6B56"
AMBER = "#DB8A1C"       # MLM; sign-only ablation; carrier-inverted cues
AMBER_DARK = "#96590A"
VERMILION = "#C8323C"   # spam; losses; frozen-layer ablation
PURPLE = "#7A4FB5"      # E5-base (never placed beside blue)
PURPLE_LIGHT = "#CDBBE6"
GRAY = "#7F8A99"        # label-only baselines
GRAY_LIGHT = "#B9C1CC"
SLATE = "#3A475A"       # 3-family ensemble

TINT_TEAL = "#EEF8F5"
TINT_BLUE = "#EFF4FB"
TINT_AMBER = "#FDF5E8"
TINT_RED = "#FCEEEF"
TINT_GRAY = "#F6F7F9"

# Point sizes at paper scale. Slide figures multiply these by _K.
FS_TITLE = 7.8
FS_LABEL = 7.0
FS_TICK = 6.6
FS_LEG = 6.4
FS_NOTE = 6.2

# Font stacks, filtered to what is installed. Naming the families outright (not
# the generic "sans-serif") is what turns on per-glyph fallback, so subscripts
# and arrows that Arial lacks come from DejaVu instead of rendering as boxes.
_INSTALLED = {f.name for f in fm.fontManager.ttflist}
SANS = [f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans") if f in _INSTALLED]
MONO = [f for f in ("Consolas", "DejaVu Sans Mono") if f in _INSTALLED]

_K = 1.0


def fs(x: float) -> float:
    return x * _K


def set_mode(slide: bool) -> None:
    """Switch between paper (1.0) and slide (slightly larger) type scales."""
    global _K
    _K = 1.08 if slide else 1.0
    plt.rcParams.update({
        "font.family": SANS,
        "font.size": fs(FS_TICK),
        "axes.labelsize": fs(FS_LABEL),
        "axes.labelcolor": TEXT,
        "axes.labelpad": 3.0,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.6,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "xtick.labelsize": fs(FS_TICK),
        "ytick.labelsize": fs(FS_TICK),
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "lines.solid_capstyle": "round",
        "legend.fontsize": fs(FS_LEG),
        "legend.frameon": False,
        "hatch.linewidth": 0.5,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


set_mode(False)

DS9 = [
    ("vi_sms", "VI SMS", 2),
    ("vi_ocd", "ViOCD", 2),
    ("vsfc_topic", "VSFC", 4),
    ("vsmec", "VSMEC", 7),
    ("vihsd", "ViHSD", 3),
    ("sst2", "SST-2", 2),
    ("ag_news", "AG News", 4),
    ("dbpedia14", "DBpedia-14", 14),
    ("banking77", "Banking77", 77),
]
DS9_KEYS = [k for k, _, _ in DS9]
N_VI = 5  # the first five DS9 entries are Vietnamese


# ---------------------------------------------------------------------------
# Layout and styling helpers
# ---------------------------------------------------------------------------
def new_fig(w: float, h: float) -> plt.Figure:
    return plt.figure(figsize=(w, h))


def add_ax(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Add axes at an explicit position given in inches from the bottom-left."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def header(fig: plt.Figure, x: float, title: str, handles: list | None = None,
           ncol: int = 2, top: float = 0.03) -> None:
    """Panel title plus an optional legend, both left-aligned at x (inches)."""
    fw, fh = fig.get_size_inches()
    y = fh - top
    fig.text(x / fw, y / fh, title, ha="left", va="top", fontsize=fs(FS_TITLE),
             fontweight="bold", color=INK)
    if handles:
        fig.legend(handles=handles, loc="upper left",
                   bbox_to_anchor=(x / fw, (y - 0.185 * _K) / fh),
                   ncol=ncol, frameon=False, fontsize=fs(FS_LEG), handlelength=1.7,
                   handletextpad=0.5, columnspacing=1.1, labelspacing=0.32,
                   borderaxespad=0.0, borderpad=0.0, labelcolor=TEXT)


def head_h(rows: int) -> float:
    """Height in inches of a header band holding a title and `rows` legend rows."""
    return (0.24 + 0.125 * rows) * _K + 0.03


def style_ax(ax: plt.Axes, grid: str = "y", left: bool = True, bottom: bool = True) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if not left:
        ax.tick_params(axis="y", length=0, pad=4)
    if not bottom:
        ax.tick_params(axis="x", length=0)
    if grid in ("x", "y", "both"):
        ax.grid(axis=grid, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.svg", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.svg and {stem}.pdf")


def sgn(v: float, nd: int = 2) -> str:
    """Signed number with a true minus sign."""
    return f"{v:+.{nd}f}".replace("-", "−")


def line_h(color, ls="-", marker=None, mfc=None, lw=1.5, ms=4.0, label="") -> Line2D:
    return Line2D([0], [0], color=color, ls=ls, lw=lw, marker=marker, ms=ms,
                  mfc=color if mfc is None else mfc, mec=color if mfc == "white" else "white",
                  mew=0.9 if mfc == "white" else 0.5, label=label)


def mark_h(marker, color, mfc=None, ms=4.6, label="", alpha=1.0) -> Line2D:
    open_ = mfc == "white"
    return Line2D([0], [0], ls="none", marker=marker, ms=ms, alpha=alpha,
                  mfc=color if mfc is None else mfc, mec=color if open_ else "white",
                  mew=1.0 if open_ else 0.5, label=label)


def mean_ci95(vals: np.ndarray | pd.Series) -> tuple[float, float]:
    """Return (mean, half-width of two-sided 95% Student-t CI)."""
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return np.nan, np.nan
    m = float(arr.mean())
    if n == 1:
        return m, 0.0
    se = float(arr.std(ddof=1) / np.sqrt(n))
    return m, float(stats.t.ppf(0.975, df=n - 1) * se)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


# =============================================================================
# FIG 1: Vietnamese SMS forensic audit
# =============================================================================
def make_fig1(stem: str = "fig1_vi_sms_audit", W: float = PAPER_W, H: float = 2.35) -> None:
    d_off = data.load("vi_sms", "official")
    d_hb = data.load("vi_sms", "heldout_batch")
    df = pd.concat([d_off.train, d_off.test], ignore_index=True)
    heldout_dates = set(pd.to_datetime(d_hb.test["date"]).dt.strftime("%Y-%m-%d"))

    corpus_ham_pct = 100.0 * float((df["label"] == 0).mean())
    n_ham_tot = int((df["label"] == 0).sum())
    n_spam_tot = int((df["label"] == 1).sum())

    df["day"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    by_day = df.groupby(["day", "label"]).size().unstack(fill_value=0).sort_index()
    days = list(by_day.index)
    ham_c = by_day[0].values
    spam_c = by_day[1].values

    toks = [set(features.ngrams(t)) for t in df["text"]]
    # Only cues whose ham share exceeds the corpus base rate count as carrier-inverted;
    # <url> (71.0% ham) is slightly MORE spam-prone than the corpus and is not flagged.
    cue_specs = [
        ("<tb>", "[TB] carrier notice", False),
        ("<qc>", "[QC] ad notice", False),
        ("otp", "OTP code (otp)", False),
        ("truy cập", "truy cập ('visit')", True),
        ("tặng", "tặng ('gift/offer')", True),
        ("tại <url>", "tại <url> ('at link')", True),
        ("<url>", "Any URL (<url>)", False),
        ("link", "Word 'link'", False),
    ]
    cue_rows = []
    for tok, label, inv in cue_specs:
        m = np.array([tok in s for s in toks])
        h = int((df.loc[m, "label"] == 0).sum())
        s = int((df.loc[m, "label"] == 1).sum())
        cue_rows.append((label, h, s, h / (h + s), inv))

    fig = new_fig(W, H)
    split = 0.455 * W
    hh = head_h(1)

    # ---- (a) messages per collection date ---------------------------------
    ax1 = add_ax(fig, 0.44, 0.52 * _K, split - 0.44 - 0.14, H - hh - 0.52 * _K)
    x = np.arange(len(days))
    ymax = 1.16 * float((ham_c + spam_c).max())
    for i, d in enumerate(days):
        if d in heldout_dates:
            ax1.axvspan(i - 0.5, i + 0.5, color=TINT_TEAL, ec="none", zorder=0)
            ax1.scatter([i], [ham_c[i] + spam_c[i] + 0.045 * ymax], marker="v", s=20 * _K,
                        color=TEAL, edgecolor="white", lw=0.4, zorder=6)
    ax1.bar(x, ham_c, color=BLUE, width=0.72, zorder=3)
    ax1.bar(x, spam_c, bottom=ham_c, color=VERMILION, width=0.72, ec="white", lw=0.5, zorder=3)
    style_ax(ax1, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels([d[5:] for d in days], rotation=90, fontsize=fs(5.9))
    ax1.tick_params(axis="x", length=0, pad=2)
    ax1.set_xlim(-0.7, len(days) - 0.3)
    ax1.set_ylim(0, ymax)
    ax1.set_ylabel("Messages collected")
    ax1.set_xlabel("Collection date (2026, month-day)")

    note = dict(fontsize=fs(FS_NOTE), color=INK, linespacing=1.25, zorder=7)
    lead = dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1.5, shrinkB=1.5)
    j_mask = df["day"].isin(["2026-07-22", "2026-07-23", "2026-07-24"])
    j_spam = int((df.loc[j_mask, "label"] == 1).sum())
    j_ham = int((df.loc[j_mask, "label"] == 0).sum())
    j_idx = [days.index(d) for d in ("2026-07-22", "2026-07-23", "2026-07-24") if d in days]
    j_top = max(ham_c[i] + spam_c[i] for i in j_idx)
    ax1.annotate(f"Jul 22–24\n{j_spam} spam, {j_ham} ham", xy=(float(np.mean(j_idx)), j_top + 0.02 * ymax),
                 xytext=(float(np.mean(j_idx)), j_top + 0.20 * ymax), ha="center", va="bottom",
                 arrowprops=lead, **note)
    i_aug = days.index("2026-08-03")
    ax1.annotate(f"Aug 3\n{ham_c[i_aug]} ham, {spam_c[i_aug]} spam",
                 xy=(i_aug - 0.42, ham_c[i_aug] * 0.97), xytext=(i_aug - 1.5, ham_c[i_aug] * 0.97),
                 ha="right", va="center", arrowprops=lead, **note)

    header(fig, 0.0, "(a) Collection dates are almost label-pure", ncol=3, handles=[
        Patch(color=BLUE, label=f"Ham ({n_ham_tot:,})"),
        Patch(color=VERMILION, label=f"Spam / scam ({n_spam_tot:,})"),
        mark_h("v", TEAL, ms=4.4, label="Held-out test day"),
    ])

    # ---- (b) class share when a cue appears -------------------------------
    lab_w, note_w = 1.10 * _K, 0.86 * _K
    ax2 = add_ax(fig, split + lab_w, 0.36 * _K, W - split - lab_w - note_w, H - hh - 0.36 * _K + 0.02)
    n = len(cue_rows)
    y = np.arange(n)[::-1]
    ham_pct = np.array([r[3] * 100.0 for r in cue_rows])
    inv_ys = [yi for yi, r in zip(y, cue_rows) if r[4]]
    ax2.axhspan(min(inv_ys) - 0.5, max(inv_ys) + 0.5, xmin=0, xmax=1, color=TINT_AMBER, zorder=0)
    ax2.barh(y, ham_pct, color=BLUE, height=0.64, zorder=3)
    ax2.barh(y, 100.0 - ham_pct, left=ham_pct, color=VERMILION, height=0.64, ec="white", lw=0.7, zorder=3)
    ax2.plot([corpus_ham_pct] * 2, [-0.5, n - 0.5], color=INK, ls=(0, (3, 2)), lw=0.9, zorder=5)
    ax2.text(corpus_ham_pct, n - 0.42, f"corpus base rate, {corpus_ham_pct:.1f}% ham", ha="center",
             va="bottom", fontsize=fs(FS_NOTE), color=INK)

    style_ax(ax2, "none", left=False)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in cue_rows])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.5, n + 0.05)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Class share when the token appears")

    # Labels start at the left of their segment and must end before the base-rate
    # line; when the counts do not fit in that room they are dropped.
    bar_in = (W - split - lab_w - note_w) / 100.0          # inches per percentage point
    for yi, (_, h, s, ph, _) in zip(y, cue_rows):
        pct = ph * 100.0
        if pct >= 50:
            txt, x0, room = f"{pct:.0f}% ham ({h:,}/{h + s:,})", 0.0, min(pct, corpus_ham_pct)
        else:
            txt, x0, room = f"{100 - pct:.0f}% spam ({s:,}/{h + s:,})", pct, corpus_ham_pct - pct
        if len(txt) * 0.53 * fs(6.0) / 72 > room * bar_in - 0.10:
            txt = txt.split(" (")[0]
        ax2.text(x0 + 3.0, yi, txt, va="center", ha="left", color="white", fontsize=fs(6.0),
                 fontweight="bold", zorder=6)

    y_hi, y_lo = max(inv_ys) + 0.36, min(inv_ys) - 0.36
    ax2.plot([103.5, 103.5], [y_lo, y_hi], color=AMBER, lw=1.6, solid_capstyle="butt", clip_on=False, zorder=5)
    ax2.text(106.5, (y_hi + y_lo) / 2, "carrier notices\npush these cues\nabove the\nbase rate", va="center",
             ha="left", fontsize=fs(FS_NOTE), color=AMBER_DARK, linespacing=1.22, clip_on=False)
    ax2.text(103.0, y[6], "near base\nrate", va="center", ha="left", fontsize=fs(FS_NOTE),
             color=MUTED, linespacing=1.15, clip_on=False)
    for tick, r in zip(ax2.get_yticklabels(), cue_rows):
        if r[4]:
            tick.set_color(AMBER_DARK)
            tick.set_fontweight("bold")

    header(fig, split + 0.10, "(b) Carrier notices invert lexical spam cues")
    save_both(fig, stem)


# =============================================================================
# FIG 2 (paper) + figS_neurons (slides): flat hairline diagrams
# Panel (b) is read from writes/vi_sms/opus_1.json.
# =============================================================================
DU = 9.68   # diagram coordinate width; every x below is in these units


def _card(ax, x, y, w, h, fc="white", ec=SPINE, lw=0.8, r=0.05, stripe=None, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))
    if stripe:
        ax.add_patch(Rectangle((x + 0.045, y + 0.06), 0.045, h - 0.12, facecolor=stripe,
                               edgecolor="none", zorder=z + 1))


def _arrow_head(ax, x1, y1, color, z=6):
    hl, hw = 0.085, 0.045
    ax.add_patch(Polygon([(x1, y1), (x1 - hl, y1 + hw), (x1 - hl, y1 - hw)], closed=True,
                         facecolor=color, edgecolor="none", zorder=z))


def _h_arrow(ax, x0, x1, y, color=TEXT, lw=1.0):
    ax.plot([x0, x1 - 0.06], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=5)
    _arrow_head(ax, x1, y, color)


def _bezier(ax, p0, p3, color, lw=1.0, alpha=1.0, z=3):
    (x0, y0), (x3, y3) = p0, p3
    dx = (x3 - x0) * 0.5
    verts = [(x0, y0), (x0 + dx, y0), (x3 - dx, y3), (x3, y3)]
    ax.add_patch(PathPatch(Path(verts, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                           facecolor="none", edgecolor=color, linewidth=lw, alpha=alpha, zorder=z))


def _ribbon(ax, p0, p3, half_w, color, z=3):
    (x0, y0), (x3, y3) = p0, p3
    dx = (x3 - x0) * 0.5
    top = [(x0, y0 + half_w), (x0 + dx, y0 + half_w), (x3 - dx, y3 + half_w), (x3, y3 + half_w)]
    bot = [(x3, y3 - half_w), (x3 - dx, y3 - half_w), (x0 + dx, y0 - half_w), (x0, y0 - half_w)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(top + bot + [top[0]], codes), facecolor=color, edgecolor="none",
                           alpha=0.16, zorder=z))
    _bezier(ax, p0, p3, color, lw=1.1, alpha=0.9, z=z + 1)
    return 0.5 * (x0 + x3), 0.5 * (y0 + y3)


def _load_opus_neurons() -> list[tuple[str, list[tuple[str, float]], float, float, int]]:
    """Read real Opus 5.5 VI SMS draft #1 weights from writes/vi_sms/opus_1.json."""
    rec = json.loads((WRITES / "vi_sms" / "opus_1.json").read_text(encoding="utf-8"))
    rj = json.loads(rec["reply"])
    out_w = rj["output"]["weights"]
    wanted = ["otp_code", "lawful_ad_optout", "suspicious_link", "prize_gift_lure"]
    by_name = {u["name"]: (i, u) for i, u in enumerate(rj["hidden_units"])}
    rows = []
    for name in wanted:
        idx, u = by_name[name]
        w_dict = u["weights"]
        # Deterministic sort: descending |w|, then alphabetical for ties; show top 3
        top3 = sorted(w_dict.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:3]
        w_ham = float(out_w["ham"][idx])
        w_spam = float(out_w["spam_or_scam"][idx])
        rows.append((name, [(k, float(v)) for k, v in top3], w_ham, w_spam, len(w_dict)))
    return rows


def _pipeline_height(card_h: float, title: bool) -> float:
    return card_h + (0.42 if title else 0.08)


def _draw_pipeline(ax, y0: float, k: float, card_h: float = 1.12,
                   title: str | None = "(a) WarmDraft pipeline") -> None:
    cy = y0 + 0.04
    y_mid = cy + card_h / 2
    if title:
        ax.text(0.04, cy + card_h + 0.20, title, fontsize=k * 8.0, fontweight="bold", color=INK, va="center")

    steps = [
        (0.04, 2.08, "1", "Unlabelled inputs", BLUE, BLUE_DARK, "Class definitions + 2k vocabulary\n0 labels · 0 raw documents"),
        (2.32, 2.08, "2", "Offline LLM draft", TEAL, TEAL_DARK, "3 LLM families · 81 drafts\nOpus/Astra: \\$0.34 mean per draft"),
        (4.60, 2.08, "3", "Written BoW-MLP", SLATE, INK, "0.2 MB sparse weights (H = 16)\nnamed units · usable at 0 labels"),
    ]
    for sx, sw, num, ttl, acc, tc, body in steps:
        _card(ax, sx, cy, sw, card_h, ec=acc if num == "2" else SPINE, lw=1.0 if num == "2" else 0.8, r=0.055)
        ax.add_patch(FancyBboxPatch((sx + 0.10, cy + card_h - 0.33), 0.22, 0.22,
                                    boxstyle="round,pad=0,rounding_size=0.04", facecolor=acc,
                                    edgecolor="none", zorder=5))
        ax.text(sx + 0.21, cy + card_h - 0.225, num, ha="center", va="center", fontsize=k * 6.6,
                fontweight="bold", color="white", zorder=6)
        ax.text(sx + 0.42, cy + card_h - 0.225, ttl, ha="left", va="center", fontsize=k * 7.3,
                fontweight="bold", color=tc, zorder=6)
        ax.plot([sx + 0.10, sx + sw - 0.10], [cy + card_h - 0.43] * 2, color=GRID, lw=0.7, zorder=4)
        ax.text(sx + sw / 2, cy + (card_h - 0.43) / 2, body, ha="center", va="center", fontsize=k * 6.2,
                color=TEXT, linespacing=1.35, zorder=5)

    _h_arrow(ax, 2.15, 2.30, y_mid)
    _h_arrow(ax, 4.43, 4.58, y_mid)

    jx, px, pw = 6.86, 7.10, 2.54
    ph = card_h / 2 - 0.03
    ax.plot([6.68, jx], [y_mid, y_mid], color=TEXT, lw=1.0, zorder=4)
    for (py, fc, acc, tc, ttl, body) in [
        (cy + card_h - ph, TINT_BLUE, BLUE, BLUE_DARK, "Path A · laptop CPU",
         "<1 s fit (optional 1-layer W₂W₁)\n+ Vietnamese bigram aliasing"),
        (cy, TINT_TEAL, TEAL, TEAL_DARK, "Path B · single GPU",
         "distil into PhoBERT / DistilBERT\n≤4k local texts · KL replay if b < C"),
    ]:
        _card(ax, px, py, pw, ph, fc=fc, ec=acc, lw=0.8, r=0.05, stripe=acc)
        ax.text(px + 0.17, py + ph - (0.115 if ph < 0.55 else 0.17), ttl, ha="left", va="center", fontsize=k * 7.3,
                fontweight="bold", color=tc, zorder=5)
        ax.text(px + 0.17, py + (ph - 0.23) / 2 + 0.035, body, ha="left", va="center", fontsize=k * 6.0,
                color=TEXT, linespacing=1.18, zorder=5)
        _bezier(ax, (jx, y_mid), (px - 0.07, py + ph / 2), acc, lw=1.1, z=5)
        _arrow_head(ax, px - 0.01, py + ph / 2, acc)
    ax.scatter([jx], [y_mid], s=9, color=TEXT, zorder=7)


def _neurons_height(rp: float, title: bool, bh: float = 0.22) -> float:
    return 0.05 + 3 * rp + 2 * bh + 0.34 + (0.26 if title else 0.0)


def _draw_neurons(ax, y0: float, k: float, rp: float = 0.52, bh: float = 0.22,
                  title: str | None = "(b) Four real Opus 5.5 neurons on VI SMS (top 3 of 6–7 W₁ terms each)",
                  block_cards: bool = False) -> None:
    """rp = pitch between neuron rows, bh = half-height of one token box (diagram units).

    block_cards (slides): the two output cards become compact blocks with a filled
    title bar, sized to their text, like the deck's own blocks. The paper keeps the
    outlined cards that span their two neuron rows.
    """
    neurons = _load_opus_neurons()
    tok_dy = bh * 0.66
    ys = [y0 + 0.05 + bh + (3 - i) * rp for i in range(4)]
    y_head = ys[0] + bh + 0.17
    if title:
        ax.text(0.04, y_head + 0.28, title, fontsize=k * 8.0, fontweight="bold", color=INK, va="center")
    for x, lbl in [(1.50, "SPARSE INPUT WEIGHTS (W₁)"), (4.86, "NAMED ReLU HIDDEN UNITS"), (8.36, "OUTPUT LOGITS (W₂)")]:
        ax.text(x, y_head, lbl, ha="center", va="center", fontsize=k * 6.0, fontweight="bold", color=MUTED)

    styles = [(BLUE, TEAL, TEAL_DARK, TINT_TEAL), (BLUE, TEAL, TEAL_DARK, TINT_TEAL),
              (VERMILION, VERMILION, VERMILION, TINT_RED), (AMBER, AMBER, AMBER_DARK, TINT_AMBER)]
    g = max(1.0, k / 0.97)   # pills and weight chips grow with the type
    bar_x0, bar_max = 1.26, 0.98
    pill_x, pill_w, pill_h = 3.74, 2.24, 0.36 * g
    out_x, out_w = 7.10, 2.54

    cards = [  # (rows spanned, accent, title colour, tint, title, body, body wrapped for block cards)
        ((0, 1), BLUE, BLUE_DARK, TINT_BLUE, "Ham (legitimate)",
         "OTP codes and lawful opt-outs\nscore positive at 0 labels",
         "OTP codes and lawful\nopt-outs score positive\nat 0 labels"),
        ((2, 3), VERMILION, VERMILION, TINT_RED, "Spam / scam",
         "carrier-inverted cues can be\naudited directly in W₁",
         "carrier-inverted cues\ncan be audited directly\nin W₁"),
    ]
    dst = {}
    for (ra, rb), acc, tc, tint, ttl, body, body3 in cards:
        if block_cards:
            pt = DU / (ax.figure.get_figwidth() * 72)        # one point, in diagram units
            f_body, f_ttl, lsp = k * 6.7, k * 7.4, 1.32
            th = f_ttl * pt * 2.25                            # title bar
            ch = th + 3 * f_body * lsp * pt + 0.26            # bar + three lines + padding
            cy = (ys[ra] + ys[rb]) / 2 - ch / 2
            _card(ax, out_x, cy, out_w, ch, fc=tint, ec=acc, lw=0.9, r=0.06, z=4)
            _card(ax, out_x, cy + ch - th, out_w, th, fc=acc, ec=acc, lw=0.9, r=0.06, z=5)
            ax.add_patch(Rectangle((out_x, cy + ch - th), out_w, th * 0.5, facecolor=acc, edgecolor=acc,
                                   linewidth=0.9, zorder=5))  # square off the bar's lower corners
            ax.text(out_x + 0.16, cy + ch - th / 2, ttl, ha="left", va="center_baseline", fontsize=f_ttl,
                    fontweight="bold", color="white", zorder=6)
            ax.text(out_x + 0.16, cy + (ch - th) / 2, body3, ha="left", va="center", fontsize=f_body,
                    color=INK, linespacing=lsp, zorder=6)
        else:
            cy, ch = ys[rb] - bh, ys[ra] - ys[rb] + 2 * bh
            _card(ax, out_x, cy, out_w, ch, ec=acc, lw=0.9, r=0.05, stripe=acc, z=4)
            ax.text(out_x + 0.18, cy + ch - 0.19, ttl, ha="left", va="center", fontsize=k * 7.6,
                    fontweight="bold", color=tc, zorder=5)
            ax.plot([out_x + 0.18, out_x + out_w - 0.12], [cy + ch - 0.36] * 2, color=GRID, lw=0.7, zorder=5)
            ax.text(out_x + 0.18, cy + (ch - 0.36) / 2, body, ha="left", va="center", fontsize=k * 6.3,
                    color=TEXT, linespacing=1.3, zorder=5)
        dst[ra], dst[rb] = cy + ch / 2 + 0.16 * g, cy + ch / 2 - 0.16 * g

    for i, (yn, (name, top3, w_ham, w_spam, _), (tok_c, flow_c, n_tc, n_bg)) in enumerate(zip(ys, neurons, styles)):
        ax.add_patch(Rectangle((0.04, yn - bh), 2.90, 2 * bh, facecolor=TINT_GRAY, edgecolor=GRID,
                               linewidth=0.6, zorder=1))
        for (tok, wv), dy in zip(top3, (tok_dy, 0.0, -tok_dy)):
            yt = yn + dy
            ax.text(1.17, yt, tok, ha="right", va="center", fontsize=k * 6.8, color=INK,
                    fontweight="bold" if wv >= 1.5 else "normal", zorder=5)
            ax.add_patch(Rectangle((bar_x0, yt - 0.033), bar_max, 0.066, facecolor=GRID, edgecolor="none", zorder=2))
            ax.add_patch(Rectangle((bar_x0, yt - 0.033), max(0.08, bar_max * abs(wv) / 2.0), 0.066,
                                   facecolor=tok_c, edgecolor="none", zorder=3))
            ax.text(bar_x0 + bar_max + 0.07, yt, f"+{wv:.1f}", ha="left", va="center", fontsize=k * 6.4,
                    family=MONO, color=TEXT, zorder=5)
            _bezier(ax, (2.94, yt), (pill_x, yn + dy * 0.34), tok_c, lw=0.45 + 0.40 * abs(wv),
                    alpha=0.45 + 0.22 * abs(wv), z=3)
            ax.scatter([2.94], [yt], s=5, color=tok_c, zorder=6)

        _card(ax, pill_x, yn - pill_h / 2, pill_w, pill_h, fc=n_bg, ec=flow_c, lw=1.0, r=0.06, z=4)
        ax.text(pill_x + pill_w / 2, yn, name, ha="center", va="center", fontsize=k * 7.2,
                fontweight="bold", family=MONO, color=n_tc, zorder=5)

        w_push = max(w_ham, w_spam)
        xm, ym = _ribbon(ax, (pill_x + pill_w, yn), (out_x - 0.02, dst[i]), 0.040 + 0.018 * abs(w_push), flow_c)
        _card(ax, xm - 0.24 * g, ym - 0.10 * g, 0.48 * g, 0.20 * g, ec=flow_c, lw=0.8, r=0.04, z=6)
        ax.text(xm, ym, f"+{w_push:.1f}", ha="center", va="center", fontsize=k * 6.4, family=MONO,
                fontweight="bold", color=n_tc, zorder=7)


def _diagram_fig(w_in: float, h_units: float) -> tuple[plt.Figure, plt.Axes]:
    fig = new_fig(w_in, h_units * w_in / DU)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, DU)
    ax.set_ylim(0, h_units)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def make_fig2() -> None:
    # Paper Fig. 2: pipeline over neurons
    set_mode(False)
    hn = _neurons_height(0.50, True, bh=0.205)
    hp = _pipeline_height(1.07, True)
    fig, ax = _diagram_fig(PAPER_W, hn + 0.12 + hp)
    _draw_neurons(ax, 0.0, k=0.97, rp=0.50, bh=0.205)
    ax.plot([0.04, DU - 0.04], [hn + 0.04] * 2, color=GRID, lw=0.8)
    _draw_pipeline(ax, hn + 0.12, k=0.97, card_h=1.07)
    save_both(fig, "fig2_pipeline_neuron")


def make_slide_neurons() -> None:
    """Slide copy of the neuron half, with larger type and block-style output cards.

    (The pipeline half is drawn in slides.tex itself, from the deck's own blocks.)
    """
    set_mode(True)
    fig, ax = _diagram_fig(SLIDE_W, _neurons_height(1.02, False, bh=0.30))
    _draw_neurons(ax, 0.0, k=1.10, rp=1.02, bh=0.30, title=None, block_cards=True)
    save_both(fig, "figS_neurons")
    set_mode(False)


# =============================================================================
# FIG 3 (paper) + figS_cpu_gains, figS_e5_neon_dots, figS_ablation_collapse
# =============================================================================
def _load_cpu_8lbl_rows():
    df = pd.concat([pd.read_csv(RESULTS / "main.csv"), pd.read_csv(RESULTS / "main_ext.csv")], ignore_index=True)
    df["budget"] = df["budget"].astype(str)
    neon = pd.read_csv(RESULTS / "p5_neon_main.csv")
    neon["budget"] = neon["budget"].astype(str)

    panels = [
        ("vi_sms", "official", "VI SMS (official)", 2, True),
        ("vi_sms", "dedup_grouped", "VI SMS (dedup)", 2, True),
        ("vi_sms", "heldout_batch", "VI SMS (batch shift)", 2, True),
        ("vi_ocd", "official", "ViOCD (2)", 2, True),
        ("vsfc_topic", "official", "VSFC (4)", 4, True),
        ("vsmec", "official", "VSMEC (7)", 7, True),
        ("vihsd", "official", "ViHSD (3)", 3, True),
        ("sst2", "official", "SST-2 (2)", 2, False),
        ("ag_news", "official", "AG News (4)", 4, False),
        ("dbpedia14", "official", "DBpedia-14 (14)", 14, False),
        ("banking77", "official", "Banking77 (77)", 77, False),
    ]
    rows = []
    for ds, sch, lbl, n_cls, is_vi in panels:
        sub = df[(df["dataset"] == ds) & (df["scheme"] == sch) & (df["budget"] == "8")]
        w = sub[sub["arm"] == "written"].groupby("seed")[["macro_f1", "pr_auc"]].mean()
        r = sub[sub["arm"] == "random"].groupby("seed")[["macro_f1", "pr_auc"]].mean()
        sub_n = neon[(neon["dataset"] == ds) & (neon["scheme"] == sch) & (neon["budget"] == "8") & (neon["arm"] == "written")]
        wn = sub_n.groupby("seed")[["macro_f1", "pr_auc"]].mean()
        f1_m, f1_ci = mean_ci95(w["macro_f1"] - r["macro_f1"])
        pr_m, pr_ci = mean_ci95(w["pr_auc"] - r["pr_auc"])
        npr_m, npr_ci = mean_ci95(wn["pr_auc"] - r["pr_auc"])
        rows.append((ds, sch, lbl, n_cls, is_vi, f1_m, f1_ci, pr_m, pr_ci, npr_m, npr_ci))
    return rows


def _lang_divider(ax, y: float, x_axes: float = 0.985) -> None:
    """Dotted rule between the Vietnamese rows (above) and English rows (below)."""
    ax.axhline(y, color=SPINE, ls=(0, (1, 2)), lw=0.7, zorder=2)
    tr = ax.get_yaxis_transform()
    ax.text(x_axes, y + 0.10, "Vietnamese", transform=tr, ha="right", va="bottom", fontsize=fs(5.8),
            color=MUTED, style="italic")
    ax.text(x_axes, y - 0.12, "English", transform=tr, ha="right", va="top", fontsize=fs(5.8),
            color=MUTED, style="italic")


def _cpu_8lbl_handles() -> list:
    return [
        Patch(color=BLUE, label="Macro-F1, Opus+Astra"),
        Patch(color=BLUE_LIGHT, label="PR-AUC, Opus+Astra"),
        Patch(color=VERMILION, label="PR-AUC loss"),
        mark_h("D", TEAL, ms=4.2, label="PR-AUC, Neon"),
    ]


def _plot_cpu_8lbl_panel(ax, rows) -> None:
    y = np.arange(len(rows))[::-1]
    h = 0.34
    tr = ax.get_yaxis_transform()
    ax.axhspan(7.5, 10.5, color=BAND, zorder=0)
    ax.text(1.0, len(rows) - 0.45, "Δ F1", transform=tr, ha="right", va="bottom", fontsize=fs(5.6), color=MUTED)
    for yi, (_, _, _, _, _, f1m, _, prm, _, _, _) in zip(y, rows):
        ax.barh(yi + h / 2 + 0.02, f1m, height=h, color=BLUE, zorder=3)
        ax.barh(yi - h / 2 - 0.02, prm, height=h, color=VERMILION if prm < 0 else BLUE_LIGHT, zorder=3)
        ax.text(1.0, yi, sgn(f1m), transform=tr, va="center", ha="right", fontsize=fs(6.0),
                color=INK, fontweight="bold")
        if prm < 0:
            ax.text(prm - 0.014, yi - h / 2 - 0.02, sgn(prm), va="center", ha="right", fontsize=fs(6.0),
                    color=VERMILION, fontweight="bold")
    ax.scatter([r[9] for r in rows], y - h / 2 - 0.02, s=15 * _K, color=TEAL, marker="D",
               edgecolor="white", lw=0.5, zorder=6)
    ax.axvline(0, color=TEXT, lw=0.7, zorder=4)
    _lang_divider(ax, 3.5, x_axes=0.80)

    style_ax(ax, "x", left=False)
    ax.set_yticks(y)
    ax.set_yticklabels([r[2] for r in rows])
    ax.set_xlim(-0.30, 1.02)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Paired Δ at 8 labels (Written − Random)")


def _e5_neon_handles() -> list:
    return [
        mark_h("s", PURPLE, mfc="white", ms=4.2, label="E5, fixed prompt"),
        mark_h("^", PURPLE, ms=4.8, label="E5, best prompt"),
        mark_h("D", TEAL, ms=4.4, label="Neon, 3-draft mean"),
        mark_h("o", TEAL_LIGHT, ms=3.6, label="Neon, single draft"),
    ]


def _plot_e5_vs_neon_dotplot(ax) -> None:
    ens = pd.read_csv(RESULTS / "p5_ensemble.csv")
    e0 = ens[ens["budget"].astype(str) == "0"]
    e5 = pd.read_csv(RESULTS / "p5_zeroshot_embed.csv")
    e5_0 = e5[(e5["scheme"] == "official") & (e5["budget"].astype(str) == "0")]

    rows = []
    for ds, lbl, _ in DS9:
        e5_desc = float(e5_0[(e5_0["dataset"] == ds) & (e5_0["arm"] == "e5_desc")]["macro_f1"].mean())
        e5_best = float(e5_0[e5_0["dataset"] == ds].groupby("arm")["macro_f1"].mean().max())
        neon_drafts = e0[(e0["dataset"] == ds) & (e0["group"] == "single") & (e0["sub"].str.startswith("neon"))]
        per_draft = neon_drafts.groupby("sub")["macro_f1"].mean().values.tolist()
        rows.append((lbl, e5_desc, e5_best, float(np.mean(per_draft)), per_draft))
    rows.append(("9-set mean", float(np.mean([r[1] for r in rows])), float(np.mean([r[2] for r in rows])),
                 float(np.mean([r[3] for r in rows])), []))

    y = np.arange(len(rows))[::-1]
    ax.axhspan(-0.5, 0.5, color=BAND, zorder=0)
    ax.axhline(0.5, color=SPINE, lw=0.6, zorder=1)
    ax.axhline(len(rows) - N_VI - 0.5, color=SPINE, ls=(0, (1, 2)), lw=0.7, zorder=1)

    tr = ax.get_yaxis_transform()
    for yi, (_, ed, eb, nm, drafts) in zip(y, rows):
        ax.plot([min(ed, eb, nm), max(ed, eb, nm)], [yi, yi], color=GRAY_LIGHT, lw=1.0, zorder=2)
        if drafts:
            ax.scatter(drafts, [yi] * len(drafts), s=11 * _K, color=TEAL_LIGHT, marker="o",
                       edgecolor="none", zorder=4)
        ax.scatter([ed], [yi], s=17 * _K, facecolors="white", edgecolors=PURPLE, lw=1.0, marker="s", zorder=5)
        ax.scatter([eb], [yi], s=22 * _K, color=PURPLE, edgecolor="white", lw=0.5, marker="^", zorder=6)
        ax.scatter([nm], [yi], s=22 * _K, color=TEAL, edgecolor="white", lw=0.5, marker="D", zorder=7)
        diff = nm - eb
        ax.text(1.04, yi, sgn(diff), transform=tr, va="center", ha="left", fontsize=fs(6.0),
                color=INK if diff >= 0 else VERMILION, fontweight="bold", clip_on=False)
    ax.text(1.04, -0.035, "Neon −\nbest E5", transform=ax.transAxes, ha="left", va="top", fontsize=fs(5.6),
            color=MUTED, linespacing=1.1, clip_on=False)

    style_ax(ax, "x", left=False)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0.25, 0.97)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0.3, 0.5, 0.7, 0.9])
    ax.set_xlabel("Macro-F1 at 0 labels")


def _collapse_handles() -> list:
    return [
        line_h(BLUE, marker="o", lw=1.2, ms=3.8, label="16 labels, 95% CI (near-linear off SMS)"),
        line_h(GRAY, marker="s", mfc="white", lw=1.0, ms=3.6, label="Full data, 95% CI (MLP leads 6/9)"),
    ]


def _plot_linear_collapse_intervals(ax) -> None:
    lw = pd.read_csv(RESULTS / "p4_linear_warm.csv")
    lw["budget"] = lw["budget"].astype(str)
    panels = [
        ("vi_sms", "official", "VI SMS (official)"),
        ("vi_sms", "heldout_batch", "VI SMS (batch shift)"),
        ("vi_ocd", "official", "ViOCD"),
        ("vsfc_topic", "official", "VSFC"),
        ("vsmec", "official", "VSMEC"),
        ("vihsd", "official", "ViHSD"),
        ("sst2", "official", "SST-2"),
        ("ag_news", "official", "AG News"),
        ("dbpedia14", "official", "DBpedia-14"),
        ("banking77", "official", "Banking77"),
    ]
    y = np.arange(len(panels))[::-1]
    ax.axhspan(len(panels) - 2.5, len(panels) - 0.5, color=BAND, zorder=0)
    ax.axvline(0, color=TEXT, lw=0.7, zorder=2)

    dy = 0.17
    for yi, (ds, sch, _) in zip(y, panels):
        for bud, off, col, mk, mfc, lw_e in [("16", +dy, BLUE, "o", BLUE, 1.2), ("all", -dy, GRAY, "s", "white", 1.0)]:
            sub = lw[(lw["dataset"] == ds) & (lw["scheme"] == sch) & (lw["budget"] == bud)]
            lin = sub[sub["arm"] == "lin_w2w1"].groupby("seed")["macro_f1"].mean()
            mlp = sub[sub["arm"] == "mlp_written"].groupby("seed")["macro_f1"].mean()
            m, ci = mean_ci95((lin - mlp).dropna())
            ax.errorbar(m, yi + off, xerr=ci, fmt=mk, color=col, mfc=mfc, mec=col if mfc == "white" else "white",
                        mew=0.9 if mfc == "white" else 0.4, ms=3.6 * _K, elinewidth=lw_e, capsize=0, zorder=5)

    ax.axhline(3.5, color=SPINE, ls=(0, (1, 2)), lw=0.7, zorder=1)
    style_ax(ax, "x", left=False)
    ax.set_yticks(y)
    ax.set_yticklabels([p[2] for p in panels])
    ax.set_xlim(-0.30, 0.07)
    ax.set_ylim(-0.6, len(panels) - 0.4)
    ax.set_xticks([-0.3, -0.2, -0.1, 0.0])
    ax.set_xticklabels(["−0.3", "−0.2", "−0.1", "0"])
    ax.set_xlabel("Paired Δ Macro-F1 (W₂W₁ − MLP)", loc="right")


def make_fig3_and_slide_cpu() -> None:
    rows = _load_cpu_8lbl_rows()

    # ---- Paper Fig. 3: three panels ----------------------------------------
    set_mode(False)
    W, H = PAPER_W, 2.185
    fig = new_fig(W, H)
    hh, bot = head_h(2), 0.35
    ax1 = add_ax(fig, 0.98, bot, 1.50, H - hh - bot)
    ax2 = add_ax(fig, 3.31, bot, 1.11, H - hh - bot)
    ax3 = add_ax(fig, 5.82, bot, 1.30, H - hh - bot)
    _plot_cpu_8lbl_panel(ax1, rows)
    _plot_e5_vs_neon_dotplot(ax2)
    _plot_linear_collapse_intervals(ax3)
    header(fig, 0.0, "(a) 8-label gain over random init", _cpu_8lbl_handles())
    header(fig, 2.66, "(b) Zero labels: Neon vs. E5-base", _e5_neon_handles())
    header(fig, 4.92, "(c) 1-layer collapse vs. 2-layer MLP", _collapse_handles(), ncol=1)
    save_both(fig, "fig3_cpu_priors")

    # ---- Slide: 8-label gains + class-count scaling ------------------------
    set_mode(True)
    W, H = SLIDE_W, 2.42
    fig = new_fig(W, H)
    hh, bot = head_h(2), 0.38
    ax1 = add_ax(fig, 1.06, bot, 1.98, H - hh - bot)
    _plot_cpu_8lbl_panel(ax1, rows)
    header(fig, 0.0, "(a) 8-label gain over random init", _cpu_8lbl_handles())

    ax2 = add_ax(fig, 3.72, bot, W - 3.72 - 0.06, H - hh - bot)
    off = [r for r in rows if r[1] == "official"]
    xs = np.array([r[3] for r in off], dtype=float)
    ys = np.array([r[5] for r in off], dtype=float)
    vi_m = np.array([r[4] for r in off])
    rho, _ = stats.spearmanr(xs, ys)
    slope, intercept = np.polyfit(np.log10(xs), ys, 1)
    xg = np.logspace(np.log10(1.7), np.log10(95), 100)
    ax2.plot(xg, slope * np.log10(xg) + intercept, color=GRAY_LIGHT, ls=(0, (4, 2)), lw=1.0, zorder=2)
    ax2.scatter(xs[vi_m], ys[vi_m], s=30, color=BLUE, edgecolor="white", lw=0.6, marker="o", zorder=5)
    ax2.scatter(xs[~vi_m], ys[~vi_m], s=26, facecolors="white", edgecolors=BLUE, lw=1.1, marker="o", zorder=5)
    nice = {"vi_sms": "VI SMS", "vi_ocd": "ViOCD", "sst2": "SST-2", "ag_news": "AG News", "vihsd": "ViHSD",
            "vsfc_topic": "VSFC", "vsmec": "VSMEC", "dbpedia14": "DBpedia-14", "banking77": "Banking77"}
    offsets = {"vi_sms": (6, -5, "left"), "vi_ocd": (6, -4, "left"), "sst2": (3, 6, "right"),
               "ag_news": (-6, 2, "right"), "vihsd": (6, -2, "left"), "vsfc_topic": (-6, 2, "right"),
               "vsmec": (6, -2, "left"), "dbpedia14": (-6, 2, "right"), "banking77": (-6, -8, "right")}
    for r in off:
        dx, dy, ha = offsets[r[0]]
        ax2.annotate(nice[r[0]], (r[3], r[5]), xytext=(dx, dy), ha=ha, textcoords="offset points",
                     fontsize=fs(FS_NOTE), color=INK)
    ax2.set_xscale("log")
    ax2.set_xticks([2, 4, 7, 14, 30, 77])
    ax2.get_xaxis().set_major_formatter(ScalarFormatter())
    ax2.minorticks_off()
    ax2.set_xlim(1.0, 110)
    ax2.set_ylim(0.0, 0.82)
    style_ax(ax2, "y")
    ax2.set_xlabel("Number of classes (log scale)")
    ax2.set_ylabel("8-label Macro-F1 gain")
    header(fig, 3.30, f"(b) Gain grows with class count (ρ = {sgn(rho)})", ncol=1, handles=[
        mark_h("o", BLUE, ms=4.6, label="Vietnamese (5)"),
        mark_h("o", BLUE, mfc="white", ms=4.2, label="English (4)"),
    ])
    save_both(fig, "figS_cpu_gains")

    # ---- Slide: per-dataset E5 vs Neon + 9-set writer ladder ---------------
    ens = pd.read_csv(RESULTS / "p5_ensemble.csv"); e0 = ens[ens["budget"].astype(str) == "0"]
    e5 = pd.read_csv(RESULTS / "p5_zeroshot_embed.csv"); e5_0 = e5[(e5["scheme"] == "official") & (e5["budget"].astype(str) == "0")]
    df_3f = pd.read_csv(RESULTS / "p5_distill_3fam.csv")

    def single(prefix: str) -> float:
        sub = e0[(e0["group"] == "single") & (e0["sub"].str.startswith(prefix))]
        return float(sub.groupby("dataset")["macro_f1"].mean().reindex(DS9_KEYS).mean())

    ladder = [  # (label, 9-set mean, colour, marker, filled)
        ("E5-base, fixed prompt", float(e5_0[e5_0["arm"] == "e5_desc"].groupby("dataset")["macro_f1"].mean().reindex(DS9_KEYS).mean()), PURPLE, "s", False),
        ("E5-base, best prompt", float(e5_0.groupby(["dataset", "arm"])["macro_f1"].mean().groupby("dataset").max().reindex(DS9_KEYS).mean()), PURPLE, "^", True),
        ("Opus 5.5, 1 draft", single("opus"), BLUE, "o", False),
        ("Astra, 1 draft", single("astra"), BLUE, "o", True),
        ("3-family ensemble", float(e0[e0["group"] == "cross3"].groupby("dataset")["macro_f1"].mean().reindex(DS9_KEYS).mean()), SLATE, "X", True),
        ("Neon, 1 draft (0.2 MB)", single("neon"), TEAL, "D", True),
        ("Neon distilled (GPU)", float(df_3f[(df_3f["arm"] == "D_neon") & (df_3f["budget"] == 0)].groupby("dataset")["macro_f1"].mean().reindex(DS9_KEYS).mean()), TEAL, "D", True),
        ("Neon, 3-draft ensemble", float(e0[(e0["group"] == "same3") & (e0["sub"] == "same3_neon")].groupby("dataset")["macro_f1"].mean().reindex(DS9_KEYS).mean()), TEAL, "D", True),
    ]

    fig = new_fig(W, H)
    hh, bot = head_h(2), 0.38
    ax1 = add_ax(fig, 0.80, bot, 1.62, H - hh - bot)
    _plot_e5_vs_neon_dotplot(ax1)
    header(fig, 0.0, "(a) Zero-label Macro-F1 per dataset", _e5_neon_handles())

    ax2 = add_ax(fig, 4.22, bot, W - 4.22 - 0.40, H - hh - bot)
    yl = np.arange(len(ladder))
    v_e5b = ladder[1][1]
    ax2.plot([v_e5b, v_e5b], [1.0, len(ladder) - 0.45], color=PURPLE, ls=(0, (3, 2)), lw=0.8, zorder=2)
    ax2.text(v_e5b + 0.004, len(ladder) - 0.42, "best E5", ha="left", va="bottom", fontsize=fs(5.8), color=MUTED)
    for yi, (_, val, col, mk, filled) in zip(yl, ladder):
        ax2.plot([0.575, val], [yi, yi], color=GRID, lw=2.4, solid_capstyle="butt", zorder=1)
        ax2.scatter([val], [yi], s=30, marker=mk, zorder=4, lw=0.6 if filled else 1.1,
                    facecolors=col if filled else "white", edgecolors="white" if filled else col)
        ax2.annotate(f"{val:.3f}", (val, yi), xytext=(6, 0), textcoords="offset points", va="center",
                     ha="left", fontsize=fs(6.2), color=INK, fontweight="bold" if col == TEAL else "normal")
    style_ax(ax2, "none", left=False)
    ax2.set_yticks(yl)
    ax2.set_yticklabels([x[0] for x in ladder])
    ax2.set_xlim(0.575, 0.76)
    ax2.set_ylim(-0.6, len(ladder) - 0.1)
    ax2.set_xticks([0.60, 0.65, 0.70, 0.75])
    ax2.set_xlabel("9-set mean Macro-F1 at 0 labels")
    header(fig, 3.00, "(b) Stronger writers raise the zero-label mean")
    save_both(fig, "figS_e5_neon_dots")

    # ---- Slide: shuffled ablation curves + per-dataset collapse ------------
    df_m = pd.concat([pd.read_csv(RESULTS / "main.csv"), pd.read_csv(RESULTS / "main_ext.csv")], ignore_index=True)
    df_m["budget_s"] = df_m["budget"].astype(str)
    fig = new_fig(W, H)
    hh, bot = head_h(2), 0.38
    ax1 = add_ax(fig, 0.42, bot, 2.36, H - hh - bot)
    budgets = ["8", "16", "32", "64", "128", "256", "512", "all"]
    xs = np.arange(len(budgets))
    sub = df_m[(df_m["dataset"] == "vsfc_topic") & (df_m["scheme"] == "official")]
    for arm, _, col, ls, mk, lw_w, ms, z in ARM_STYLES:
        s_arm = sub[sub["arm"] == arm]
        ms_, cis = [], []
        for b in budgets:
            m, ci = mean_ci95(s_arm[s_arm["budget_s"] == b].groupby("seed")["macro_f1"].mean())
            ms_.append(m); cis.append(ci)
        ms_, cis = np.array(ms_), np.array(cis)
        ok = ~np.isnan(ms_)
        ax1.plot(xs[ok], ms_[ok], color=col, ls=ls, marker=mk, lw=lw_w, ms=ms, mec="white", mew=0.4, zorder=z)
        ax1.fill_between(xs[ok], ms_[ok] - cis[ok], ms_[ok] + cis[ok], color=col, alpha=0.13, lw=0, zorder=2)
    style_ax(ax1, "y")
    ax1.set_xticks(xs); ax1.set_xticklabels(budgets)
    ax1.set_xlabel("Human labels (VSFC, 4 classes)")
    ax1.set_ylabel("Macro-F1 (±95% CI)")
    header(fig, 0.0, "(a) Shuffling the vocabulary erases the lift", _arm_handles(), ncol=3)

    ax2 = add_ax(fig, 3.98, bot, W - 3.98 - 0.08, H - hh - bot)
    _plot_linear_collapse_intervals(ax2)
    header(fig, 3.02, "(b) 1-layer collapse vs. 2-layer MLP", _collapse_handles(), ncol=1)
    save_both(fig, "figS_ablation_collapse")
    set_mode(False)


# Shared by the learning-curve figures:
# (arm, label, colour, dash, marker, line width, marker size, z-order)
ARM_STYLES = [
    ("written", "Written BoW", BLUE, "-", "o", 1.6, 3.6, 6),
    ("random", "Random BoW", GRAY, (0, (4, 1.6)), "s", 1.2, 3.0, 5),
    ("shuffled", "Shuffled words", GRAY_LIGHT, (0, (1, 1.4)), "^", 1.2, 3.0, 3),
    ("sign_only", "Sign-only", AMBER, (0, (5, 1.4, 1, 1.4)), "d", 1.2, 3.2, 4),
    ("frozen_head", "Frozen layer 1", VERMILION, (0, (2.5, 1.5)), "v", 1.1, 3.0, 4),
]


def _arm_handles() -> list:
    return [Line2D([0], [0], color=col, ls=ls, marker=mk, lw=lw_w, ms=ms + 0.4, mec="white", mew=0.4, label=lbl)
            for _, lbl, col, ls, mk, lw_w, ms, _ in ARM_STYLES]


# =============================================================================
# FIG 4 (paper) + figS_gpu_forest, figS_b77_sms (slides)
#   (a) Paired D_neon - MLM @16 forest plot (df=5 seed CI and df=2 draft CI)
#   (b) Banking77 with matched head-LR controls and 95% CI bands
#   (c) Leak-free VI SMS with 95% CI bars
# =============================================================================
def _compute_distill_forest_stats():
    """Paired D_neon - MLM @16 at seed level (df=5) and draft level (df=2).
    Uses M1k_hlr for Banking77 so Table III, Fig. 4a, Fig. 4b and Table A2 agree.
    """
    d3 = pd.read_csv(RESULTS / "p5_distill_3fam.csv")
    mlm = pd.read_csv(RESULTS / "p4_mlm.csv")
    hlr = pd.read_csv(RESULTS / "p4_b77_headlr.csv")

    rows = []
    p_s_list, p_d_list = [], []
    for ds, lbl, n_cls in DS9:
        dn = d3[(d3["dataset"] == ds) & (d3["arm"] == "D_neon") & (d3["budget"] == 16)][["seed", "write", "macro_f1"]].rename(columns={"macro_f1": "dn"})
        if ds == "banking77":
            m_df = hlr[(hlr["arm"] == "M1k_hlr") & (hlr["budget"] == 16)][["seed", "macro_f1"]].rename(columns={"macro_f1": "mlm"})
        else:
            m_df = mlm[(mlm["dataset"] == ds) & (mlm["budget"] == 16)][["seed", "macro_f1"]].rename(columns={"macro_f1": "mlm"})
        merged = dn.merge(m_df, on="seed")
        merged["diff"] = merged["dn"] - merged["mlm"]

        # Seed level (n=6, df=5)
        m_s, ci_s = mean_ci95(merged["diff"])
        _, p_s = stats.ttest_1samp(merged["diff"], 0.0)

        # Draft level (n=3, df=2): average paired differences within each draft first
        by_draft = merged.groupby("write")["diff"].mean()
        _, ci_d = mean_ci95(by_draft)
        _, p_d = stats.ttest_1samp(by_draft, 0.0)

        p_s_list.append(float(p_s))
        p_d_list.append(float(p_d))
        rows.append({
            "dataset": ds, "label": f"{lbl} ({n_cls})",
            "mean": m_s, "ci_seed": ci_s, "p_seed": float(p_s),
            "ci_draft": ci_d, "p_draft": float(p_d),
        })

    for r, hs, hd in zip(rows, holm_adjust(p_s_list), holm_adjust(p_d_list)):
        r["p_holm_seed"] = hs
        r["p_holm_draft"] = hd
    return rows


def _forest_handles() -> list:
    return [
        Line2D([0], [0], color=TEAL, lw=2.6, marker="D", ms=3.6, mec="white", mew=0.5,
               label="Seed-level 95% CI (df = 5; 9/9 Holm)"),
        Line2D([0], [0], color=GRAY, lw=0.9, marker="|", ms=4.0, mew=0.9,
               label="Draft-level 95% CI (df = 2; * nom., † Holm)"),
    ]


def _plot_distill_forest(ax, forest_rows) -> None:
    y = np.arange(len(forest_rows))[::-1]
    ax.axvline(0.0, color=TEXT, lw=0.7, zorder=2)
    for idx, (yi, r) in enumerate(zip(y, forest_rows)):
        if idx % 2 == 0:
            ax.axhspan(yi - 0.5, yi + 0.5, color=TINT_GRAY, zorder=0)
        ax.errorbar(r["mean"], yi, xerr=r["ci_draft"], fmt="none", color=GRAY, elinewidth=0.9,
                    capsize=2.2, capthick=0.9, zorder=3)
        ax.errorbar(r["mean"], yi, xerr=r["ci_seed"], fmt="D", color=TEAL, mfc=TEAL, mec="white",
                    mew=0.5, ms=3.8 * _K, elinewidth=2.6, capsize=0, zorder=5)
        tag = "†" if r["p_holm_draft"] < 0.05 else ("*" if r["p_draft"] < 0.05 else "")
        ax.text(0.80, yi, f"{sgn(r['mean'])}{tag}", va="center", ha="left", fontsize=fs(6.2),
                color=INK, fontweight="bold")
    ax.axhline(len(forest_rows) - N_VI - 0.5, color=SPINE, ls=(0, (1, 2)), lw=0.7, zorder=1)
    style_ax(ax, "x", left=False)
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in forest_rows])
    ax.set_xlim(-0.05, 0.95)
    ax.set_ylim(-0.6, len(forest_rows) - 0.4)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Paired Δ Macro-F1 (Neon distil − MLM)")


def _b77_handles() -> list:
    return [
        line_h(TEAL, "-", "o", lw=1.7, label="Neon distil (1 draft)"),
        line_h(SLATE, (0, (4, 1.6)), "X", lw=1.1, label="3-family distil"),
        line_h(BLUE, "-", "s", lw=1.2, ms=3.6, label="Opus+Astra distil"),
        line_h(BLUE, (0, (1, 1.4)), "D", mfc="white", lw=1.2, ms=3.4, label="Written BoW (CPU)"),
        line_h(AMBER, (0, (4, 1.6)), "^", lw=1.3, label="MLM, 1k steps"),
        line_h(GRAY, (0, (4, 1.6)), "v", lw=1.2, label="Plain DistilBERT"),
    ]


def _plot_b77_panel(ax) -> None:
    df_d0 = pd.read_csv(RESULTS / "distill.csv")
    df_hy = pd.read_csv(RESULTS / "hybrid.csv")
    df_b77 = pd.read_csv(RESULTS / "p4_b77_fix.csv")
    df_hlr = pd.read_csv(RESULTS / "p4_b77_headlr.csv")
    df_3f = pd.read_csv(RESULTS / "p5_distill_3fam.csv")

    b_list = [0, 16, 64, 256]
    xb = np.arange(len(b_list))

    def series_ci(df, mask_fn, budgets):
        ms, cis = [], []
        for b in budgets:
            m, c = mean_ci95(df[mask_fn(df, b)].groupby("seed")["macro_f1"].mean())
            ms.append(m); cis.append(c)
        return np.array(ms), np.array(cis)

    # Matched head-LR Plain DistilBERT (E_hlr) and 1k-step MLM (M1k_hlr)
    e_m, e_c = series_ci(df_hlr, lambda d, b: (d["arm"] == "E_hlr") & (d["budget"] == b), [16, 64, 256])
    m_m, m_c = series_ci(df_hlr, lambda d, b: (d["arm"] == "M1k_hlr") & (d["budget"] == b), [16, 64, 256])
    dn_m, dn_c = series_ci(df_3f, lambda d, b: (d["dataset"] == "banking77") & (d["arm"] == "D_neon") & (d["budget"] == b), b_list)
    d3_m, d3_c = series_ci(df_3f, lambda d, b: (d["dataset"] == "banking77") & (d["arm"] == "D_ens3") & (d["budget"] == b), b_list)

    # 2-family distil: D_b77 @0, D_b77_kl @16/@64, D_b77_plain @256
    d2_m, d2_c = [], []
    for b, arm in [(0, "D_b77"), (16, "D_b77_kl"), (64, "D_b77_kl"), (256, "D_b77_plain")]:
        m, c = mean_ci95(df_b77[(df_b77["arm"] == arm) & (df_b77["budget"] == b)].groupby("seed")["macro_f1"].mean())
        d2_m.append(m); d2_c.append(c)
    d2_m, d2_c = np.array(d2_m), np.array(d2_c)

    # Written BoW CPU reference
    w0_m, w0_c = mean_ci95(df_d0[(df_d0["dataset"] == "banking77") & (df_d0["arm"] == "W") & (df_d0["budget"] == 0)].groupby("seed")["macro_f1"].mean())
    w_m_rest, w_c_rest = series_ci(df_hy, lambda d, b: (d["dataset"] == "banking77") & (d["arm"] == "W") & (d["budget"] == b), [16, 64, 256])
    w_m = np.concatenate([[w0_m], w_m_rest])
    w_c = np.concatenate([[w0_c], w_c_rest])

    ax.axvspan(-0.3, 2.5, color=BAND, zorder=0)
    tr = ax.get_xaxis_transform()
    ax.text(-0.18, 0.965, "KL replay on (b < 77)", transform=tr, ha="left", va="top", fontsize=fs(FS_NOTE), color=TEXT)
    ax.text(2.58, 0.965, "plain FT", transform=tr, ha="left", va="top", fontsize=fs(FS_NOTE), color=MUTED)

    for xs_i, ym, yc, h in zip([xb, xb, xb, xb, xb[1:], xb[1:]],
                               [dn_m, d3_m, d2_m, w_m, m_m, e_m],
                               [dn_c, d3_c, d2_c, w_c, m_c, e_c], _b77_handles()):
        col = h.get_color()
        ax.plot(xs_i, ym, color=col, ls=h.get_linestyle(), marker=h.get_marker(), lw=h.get_linewidth(),
                ms=h.get_markersize() * _K, mfc=h.get_markerfacecolor(), mec=h.get_markeredgecolor(),
                mew=h.get_markeredgewidth(), zorder=6 if col == TEAL else 4)
        ax.fill_between(xs_i, ym - yc, ym + yc, color=col, alpha=0.13, lw=0, zorder=2)

    end = dict(ha="left", fontsize=fs(6.2), color=INK)
    ax.text(3.10, dn_m[3], f"{dn_m[3]:.3f}", va="center", fontweight="bold", **end)
    # MLM and plain end within 0.03 of each other: stack both labels just below the
    # endpoints (in points, so they never overlap) and clear of the BoW marker above.
    step = fs(6.2) * 1.15
    for j, v in enumerate((m_m[2], e_m[2])):
        ax.annotate(f"{v:.3f}", (3.10, m_m[2]), xytext=(0, -2 - j * step), textcoords="offset points",
                    va="top", **end)

    style_ax(ax, "y")
    ax.set_xticks(xb); ax.set_xticklabels(["0", "16", "64", "256"])
    ax.set_xlim(-0.3, 3.62); ax.set_ylim(0.0, 0.92)
    ax.set_xlabel("Human labels (Banking77, 6 seeds)")
    ax.set_ylabel("Macro-F1 (±95% CI)")


def _leakfree_handles() -> list:
    return [
        line_h(TEAL, "-", "o", lw=1.7, label="Neon distil, dedup"),
        line_h(TEAL, (0, (4, 1.6)), "D", mfc="white", lw=1.4, ms=3.6, label="Neon distil, batch shift"),
        line_h(GRAY, "-", "s", lw=1.2, ms=3.6, label="Plain PhoBERT, dedup"),
        line_h(GRAY, (0, (4, 1.6)), "^", mfc="white", lw=1.2, label="Plain PhoBERT, batch shift"),
        mark_h("^", PURPLE, ms=4.6, label="E5-base, 0 labels"),
    ]


def _plot_leakfree_sms_panel(ax) -> None:
    lf = pd.read_csv(RESULTS / "p5_vi_sms_leakfree_distill.csv"); lf["budget"] = lf["budget"].astype(str)
    e5 = pd.read_csv(RESULTS / "p5_zeroshot_embed.csv"); e5["budget"] = e5["budget"].astype(str)
    bs = ["0", "16", "64", "256"]
    xlf = np.arange(len(bs))

    def get_mc(sch, arm, buds):
        ms, cis = [], []
        for b in buds:
            m, c = mean_ci95(lf[(lf["scheme"] == sch) & (lf["arm"] == arm) & (lf["budget"] == b)]["macro_f1"])
            ms.append(m); cis.append(c)
        return np.array(ms), np.array(cis)

    dd_dn_m, dd_dn_c = get_mc("dedup_grouped", "D_neon", bs)
    dd_e_m, dd_e_c = get_mc("dedup_grouped", "E", bs[1:])
    hb_dn_m, hb_dn_c = get_mc("heldout_batch", "D_neon", bs)
    hb_e_m, hb_e_c = get_mc("heldout_batch", "E", bs[1:])

    def e5_at0(sch):
        return float(e5[(e5["dataset"] == "vi_sms") & (e5["scheme"] == sch) & (e5["budget"] == "0") & (e5["arm"] == "e5_desc")]["macro_f1"].mean())

    e5_dd, e5_hb = e5_at0("dedup_grouped"), e5_at0("heldout_batch")

    series = [(xlf, dd_dn_m, dd_dn_c, -0.075), (xlf, hb_dn_m, hb_dn_c, +0.025),
              (xlf[1:], dd_e_m, dd_e_c, -0.025), (xlf[1:], hb_e_m, hb_e_c, +0.075)]
    for (xs_i, ym, yc, dx), h in zip(series, _leakfree_handles()):
        col = h.get_color()
        ax.errorbar(xs_i + dx, ym, yerr=[ym - np.clip(ym - yc, 0, 1), np.clip(ym + yc, 0, 1) - ym],
                    fmt="none", ecolor=col, elinewidth=0.8, capsize=0, alpha=0.75, zorder=3)
        ax.plot(xs_i + dx, ym, color=col, ls=h.get_linestyle(), marker=h.get_marker(), lw=h.get_linewidth(),
                ms=h.get_markersize() * _K, mfc=h.get_markerfacecolor(), mec=h.get_markeredgecolor(),
                mew=h.get_markeredgewidth(), zorder=6 if col == TEAL else 4)
    ax.scatter([-0.14, -0.14], [e5_dd, e5_hb], s=20 * _K, color=PURPLE, marker="^", edgecolor="white", lw=0.5, zorder=6)

    val = dict(fontsize=fs(6.2), color=INK, fontweight="bold")
    ax.text(-0.02, dd_dn_m[0] + 0.022, f"{dd_dn_m[0]:.3f}", va="bottom", ha="left", **val)
    ax.text(3.16, hb_dn_m[3] + 0.004, f"{hb_dn_m[3]:.3f}*", va="center", ha="left", **val)
    ax.text(-0.02, (e5_dd + e5_hb) / 2, f"E5: {e5_dd:.2f} dedup,\n{e5_hb:.2f} batch shift", va="center", ha="left",
            fontsize=fs(5.8), color=MUTED, linespacing=1.2)

    style_ax(ax, "y")
    ax.set_xticks(xlf); ax.set_xticklabels(bs)
    ax.set_xlim(-0.32, 3.62); ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("Human labels (VI SMS, 6 seeds)")
    ax.set_ylabel("Macro-F1 (±95% CI)")


def make_fig4_and_slide_gpu() -> list[dict]:
    forest_rows = _compute_distill_forest_stats()

    # ---- Paper Fig. 4: three panels ----------------------------------------
    set_mode(False)
    W, H = PAPER_W, 2.205
    fig = new_fig(W, H)
    hh, bot = head_h(3), 0.35
    ax1 = add_ax(fig, 0.82, bot, 1.42, H - hh - bot)
    ax2 = add_ax(fig, 2.82, bot, 1.66, H - hh - bot)
    ax3 = add_ax(fig, 5.10, bot, 2.02, H - hh - bot)
    _plot_distill_forest(ax1, forest_rows)
    _plot_b77_panel(ax2)
    _plot_leakfree_sms_panel(ax3)
    header(fig, 0.0, "(a) Neon distil beats MLM at 16 labels", _forest_handles(), ncol=1)
    header(fig, 2.40, "(b) Banking77, 77 intents", _b77_handles())
    header(fig, 4.68, "(c) Leak-free VI SMS (0% overlap)", _leakfree_handles())
    save_both(fig, "fig4_gpu_distill")

    # ---- Slide: forest + absolute 16-label comparison ----------------------
    set_mode(True)
    W, H = SLIDE_W, 2.42
    d3 = pd.read_csv(RESULTS / "p5_distill_3fam.csv")
    mlm = pd.read_csv(RESULTS / "p4_mlm.csv")
    hlr = pd.read_csv(RESULTS / "p4_b77_headlr.csv")
    e5 = pd.read_csv(RESULTS / "p5_zeroshot_embed.csv"); e5["budget"] = e5["budget"].astype(str)
    hy = pd.read_csv(RESULTS / "hybrid.csv"); t11 = pd.read_csv(RESULTS / "p4_t11_ext.csv")
    df_e = pd.concat([hy[hy["arm"] == "E"], t11[t11["arm"] == "E"]], ignore_index=True)

    fig = new_fig(W, H)
    hh, bot = head_h(2), 0.38
    ax1 = add_ax(fig, 0.92, bot, 1.92, H - hh - bot)
    _plot_distill_forest(ax1, forest_rows)
    header(fig, 0.0, "(a) Paired gain over MLM at 16 labels", _forest_handles(), ncol=1)

    ax2 = add_ax(fig, 3.98, bot, W - 3.98 - 0.08, H - hh - bot)
    y = np.arange(len(DS9))[::-1]
    for idx, (yi, (ds, _, _)) in enumerate(zip(y, DS9)):
        if idx % 2 == 0:
            ax2.axhspan(yi - 0.5, yi + 0.5, color=TINT_GRAY, zorder=0)
        ev = float(hlr[(hlr["arm"] == "E_hlr") & (hlr["budget"] == 16)]["macro_f1"].mean() if ds == "banking77"
                   else df_e[(df_e["dataset"] == ds) & (df_e["budget"] == 16)]["macro_f1"].mean())
        mv = float(hlr[(hlr["arm"] == "M1k_hlr") & (hlr["budget"] == 16)]["macro_f1"].mean() if ds == "banking77"
                   else mlm[(mlm["dataset"] == ds) & (mlm["budget"] == 16)]["macro_f1"].mean())
        e5v = float(e5[(e5["dataset"] == ds) & (e5["scheme"] == "official") & (e5["arm"] == "e5_lr_c10") & (e5["budget"] == "16")]["macro_f1"].mean())
        dnv = float(d3[(d3["dataset"] == ds) & (d3["arm"] == "D_neon") & (d3["budget"] == 16)]["macro_f1"].mean())
        d3v = float(d3[(d3["dataset"] == ds) & (d3["arm"] == "D_ens3") & (d3["budget"] == 16)]["macro_f1"].mean())
        pts = [ev, mv, e5v, dnv, d3v]
        ax2.plot([min(pts), max(pts)], [yi, yi], color=GRAY_LIGHT, lw=1.0, zorder=1)
        ax2.scatter(ev, yi, s=20, facecolors="white", edgecolors=GRAY, lw=1.0, marker="o", zorder=4)
        ax2.scatter(e5v, yi, s=24, color=PURPLE, edgecolor="white", lw=0.5, marker="^", zorder=4)
        ax2.scatter(mv, yi, s=20, color=AMBER, edgecolor="white", lw=0.5, marker="s", zorder=5)
        ax2.scatter(d3v, yi, s=26, color=SLATE, edgecolor="white", lw=0.5, marker="X", zorder=6)
        ax2.scatter(dnv, yi, s=24, color=TEAL, edgecolor="white", lw=0.5, marker="D", zorder=7)
    ax2.axhline(len(DS9) - N_VI - 0.5, color=SPINE, ls=(0, (1, 2)), lw=0.7, zorder=1)
    style_ax(ax2, "x", left=False)
    ax2.set_yticks(y); ax2.set_yticklabels([lbl for _, lbl, _ in DS9])
    ax2.set_xlim(-0.02, 1.02); ax2.set_ylim(-0.6, len(DS9) - 0.4)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel("Macro-F1 at 16 labels")
    header(fig, 3.28, "(b) Absolute Macro-F1 at 16 labels", ncol=3, handles=[
        mark_h("o", GRAY, mfc="white", ms=4.2, label="Plain BERT"),
        mark_h("s", AMBER, ms=4.2, label="MLM"),
        mark_h("^", PURPLE, ms=4.8, label="E5 probe"),
        mark_h("X", SLATE, ms=4.8, label="3-family distil"),
        mark_h("D", TEAL, ms=4.4, label="Neon distil"),
    ])
    save_both(fig, "figS_gpu_forest")

    # ---- Slide: Banking77 + leak-free VI SMS -------------------------------
    fig = new_fig(W, H)
    hh, bot = head_h(3), 0.38
    half = W / 2
    ax1 = add_ax(fig, 0.42, bot, half - 0.42 - 0.20, H - hh - bot)
    ax2 = add_ax(fig, half + 0.52, bot, half - 0.52 - 0.10, H - hh - bot)
    _plot_b77_panel(ax1)
    _plot_leakfree_sms_panel(ax2)
    header(fig, 0.0, "(a) Banking77, 77 intents", _b77_handles())
    header(fig, half + 0.10, "(b) Leak-free VI SMS (0% overlap)", _leakfree_handles())
    save_both(fig, "figS_b77_sms")
    set_mode(False)

    return forest_rows


# =============================================================================
# APPENDIX FIG A1 (+ slide copy): 2x3 CPU learning curves, +-1 SE
# =============================================================================
def make_figA1_learning_curves(stem: str = "figA1_learning_curves", W: float = PAPER_W, H: float = 3.80) -> None:
    df = pd.concat([pd.read_csv(RESULTS / "main.csv"), pd.read_csv(RESULTS / "main_ext.csv")], ignore_index=True)
    df["budget_s"] = df["budget"].astype(str)
    budgets = ["8", "16", "32", "64", "128", "256", "512", "all"]
    panels = [
        ("vi_sms", "official", "VI SMS, official (2 classes)"),
        ("vi_sms", "heldout_batch", "VI SMS, batch shift (2 classes)"),
        ("vi_ocd", "official", "ViOCD (2 classes)"),
        ("vsfc_topic", "official", "VSFC (4 classes)"),
        ("dbpedia14", "official", "DBpedia-14 (14 classes)"),
        ("banking77", "official", "Banking77 (77 classes)"),
    ]

    fig = new_fig(W, H)
    left, right, gap_x = 0.44, 0.06, 0.34
    top, bot, gap_y = 0.24 * _K + 0.20, 0.36 * _K, 0.30 * _K
    pw = (W - left - right - 2 * gap_x) / 3
    ph = (H - top - bot - gap_y) / 2
    xs = np.arange(len(budgets))
    fw, fh = fig.get_size_inches()

    for i, (ds, sch, title) in enumerate(panels):
        r, c = divmod(i, 3)
        x0 = left + c * (pw + gap_x)
        y0 = bot + (1 - r) * (ph + gap_y)
        ax = add_ax(fig, x0, y0, pw, ph)
        ax.axvspan(-0.4, 3.4, color=BAND, zorder=0)
        sub = df[(df["dataset"] == ds) & (df["scheme"] == sch)]
        for arm, _, col, ls, mk, lw_w, ms, z in ARM_STYLES:
            s_arm = sub[sub["arm"] == arm]
            means, ses = [], []
            for b in budgets:
                sb = s_arm[s_arm["budget_s"] == b]
                if sb.empty:
                    means.append(np.nan); ses.append(np.nan)
                else:
                    ps = sb.groupby("seed")["macro_f1"].mean()
                    means.append(float(ps.mean()))
                    ses.append(float(ps.std(ddof=1) / np.sqrt(len(ps))) if len(ps) > 1 else 0.0)
            means, ses = np.array(means), np.array(ses)
            ok = ~np.isnan(means)
            ax.plot(xs[ok], means[ok], color=col, ls=ls, marker=mk, lw=lw_w, ms=ms, mec="white", mew=0.4, zorder=z)
            ax.fill_between(xs[ok], means[ok] - ses[ok], means[ok] + ses[ok], color=col, alpha=0.14, lw=0, zorder=2)
        style_ax(ax, "y")
        ax.set_xlim(-0.4, len(budgets) - 0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels(budgets if r == 1 else [])
        ax.locator_params(axis="y", nbins=5)
        fig.text(x0 / fw, (y0 + ph + 0.05) / fh, title, ha="left", va="bottom", fontsize=fs(FS_LABEL + 0.2),
                 fontweight="bold", color=INK)
        if c == 0:
            ax.set_ylabel("Macro-F1 (±1 SE)")
        if r == 1:
            ax.set_xlabel("Human labelled examples")
        if i == 0:
            ax.text(1.5, 0.975, "8–64 labels", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=fs(5.8), color=MUTED)

    fig.legend(handles=_arm_handles(), loc="upper left", bbox_to_anchor=(left / fw, (fh - 0.04) / fh),
               ncol=5, frameon=False, fontsize=fs(FS_LEG + 0.3), handlelength=2.4, columnspacing=1.6,
               borderaxespad=0.0, borderpad=0.0, labelcolor=TEXT)
    save_both(fig, stem)


# =============================================================================
# APPENDIX FIG A2 + slides: Vietnamese diacritics and VI SMS diagnostics
# The T16-url table is computed directly from results/p4_prior_reg.csv.
# =============================================================================
def _load_url_edit_from_csv() -> pd.DataFrame:
    """Compute T16-url official PR-AUC rows directly from results/p4_prior_reg.csv."""
    pr = pd.read_csv(RESULTS / "p4_prior_reg.csv")
    u = pr[(pr["mode"] == "url") & (pr["scheme"] == "official")].copy()
    u["budget"] = u["budget"].astype(str)
    rows = []
    for bud in ("0", "8", "16", "64", "256", "all"):
        sub = u[u["budget"] == bud]
        base = sub[sub["variant"] == "written_base"].groupby("seed")[["pr_auc", "macro_f1"]].mean()
        nurl = sub[sub["variant"] == "no_url"].groupby("seed")[["pr_auc", "macro_f1"]].mean()
        nw6 = sub[sub["variant"] == "no_wrong6"].groupby("seed")[["pr_auc", "macro_f1"]].mean()
        rows.append({
            "budget": bud,
            "base_pr": float(base["pr_auc"].mean()),
            "no_url_pr": float(nurl["pr_auc"].mean()),
            "no_w6_pr": float(nw6["pr_auc"].mean()),
            "no_url_delta": float((nurl["pr_auc"] - base["pr_auc"]).mean()),
            "f1_delta": float((nurl["macro_f1"] - base["macro_f1"]).mean()),
        })
    return pd.DataFrame(rows)


def _diac_bar_handles() -> list:
    return [
        Patch(color=BLUE_LIGHT, label="Written BoW (CPU)"),
        Patch(color=BLUE, label="+ bigram aliasing (CPU)"),
        Patch(color=TEAL_LIGHT, label="3-family PhoBERT (GPU)"),
        Patch(color=TEAL, label="+ DiacUDA (GPU)"),
    ]


def _diac_ci_handles() -> list:
    return [
        line_h(BLUE, marker="o", lw=1.2, ms=3.8, label="Bigram aliasing, 95% CI (5/5 above −0.005)"),
        line_h(TEAL, marker="s", mfc="white", lw=1.2, ms=3.6, label="DiacUDA, 95% CI (2/5 within −0.015)"),
    ]


def _plot_diac_panels(ax1, ax2) -> None:
    cpu_d = pd.read_csv(RESULTS / "p5_vi_diac_cpu.csv"); cpu_d["budget"] = cpu_d["budget"].astype(str)
    gpu_d = pd.read_csv(RESULTS / "p5_vi_diac_gpu.csv"); gpu_d["budget"] = gpu_d["budget"].astype(str)
    vi_order = [(k, lbl) for k, lbl, _ in DS9[:N_VI]]

    # Panel (a): zero-label unaccented (nodiac) F1 across 5 VI sets + mean
    base_nd, bg_nd, ens_nd, uda_nd = [], [], [], []
    for ds, _ in vi_order:
        base_nd.append(float(cpu_d[(cpu_d.dataset == ds) & (cpu_d.budget == "0") & (cpu_d["mode"] == "base") & (cpu_d.regime == "nodiac")].macro_f1.mean()))
        bg_nd.append(float(cpu_d[(cpu_d.dataset == ds) & (cpu_d.budget == "0") & (cpu_d["mode"] == "clone_bigram") & (cpu_d.regime == "nodiac")].macro_f1.mean()))
        ens_nd.append(float(gpu_d[(gpu_d.dataset == ds) & (gpu_d.budget == "0") & (gpu_d.arm == "D_ens3") & (gpu_d.regime == "nodiac")].macro_f1.mean()))
        uda_nd.append(float(gpu_d[(gpu_d.dataset == ds) & (gpu_d.budget == "0") & (gpu_d.arm == "diacuda") & (gpu_d.regime == "nodiac")].macro_f1.mean()))
    labels_a = [lbl for _, lbl in vi_order] + ["5-set\nmean"]
    for arr in (base_nd, bg_nd, ens_nd, uda_nd):
        arr.append(float(np.mean(arr)))

    xb = np.arange(len(labels_a))
    wb = 0.19
    ax1.axvspan(4.5, 5.66, color=BAND, zorder=0)
    for off, vals, col in [(-1.5, base_nd, BLUE_LIGHT), (-0.5, bg_nd, BLUE), (0.5, ens_nd, TEAL_LIGHT), (1.5, uda_nd, TEAL)]:
        ax1.bar(xb + off * wb, vals, width=wb - 0.02, color=col, zorder=3)
    val = dict(ha="center", va="bottom", fontsize=fs(6.0), fontweight="bold", color=INK)
    ax1.text(2 - 0.5 * wb, bg_nd[2] + 0.012, f"{sgn(bg_nd[2] - base_nd[2])}*", **val)
    ax1.text(1 + 1.5 * wb, uda_nd[1] + 0.012, f"{sgn(uda_nd[1] - ens_nd[1])}*", **val)
    ax1.text(5 - 0.5 * wb + 0.08, bg_nd[5] + 0.012, f"{bg_nd[5]:.2f}", **{**val, "ha": "right"})
    ax1.text(5 + 1.5 * wb - 0.08, uda_nd[5] + 0.012, f"{uda_nd[5]:.2f}", **{**val, "ha": "left"})
    style_ax(ax1, "y")
    ax1.tick_params(axis="x", length=0)
    ax1.set_xticks(xb); ax1.set_xticklabels(labels_a)
    ax1.set_xlim(-0.55, 5.66); ax1.set_ylim(0, 0.92)
    ax1.set_ylabel("Unaccented Macro-F1, 0 labels")

    # Panel (b): cost on clean accented text (paired delta @0 with 95% CI)
    y = np.arange(len(vi_order))[::-1]
    ax2.axvline(0.0, color=TEXT, lw=0.7, zorder=2)
    ax2.axvline(-0.015, color=VERMILION, lw=0.8, ls=(0, (1, 1.6)), zorder=2)
    ax2.text(-0.019, -0.84, "−0.015 tolerance", ha="right", va="bottom", fontsize=fs(5.8), color=VERMILION)
    dy = 0.17
    for yi, (ds, _) in zip(y, vi_order):
        sub_c = cpu_d[(cpu_d.dataset == ds) & (cpu_d.budget == "0") & (cpu_d.regime == "orig")]
        diff_c = (sub_c[sub_c["mode"] == "clone_bigram"].groupby("write")["macro_f1"].mean()
                  - sub_c[sub_c["mode"] == "base"].groupby("write")["macro_f1"].mean()).dropna()
        mc, cc = mean_ci95(diff_c)
        ax2.errorbar(mc, yi + dy, xerr=cc, fmt="o", color=BLUE, mfc=BLUE, mec="white", mew=0.4,
                     ms=3.8 * _K, elinewidth=1.2, capsize=0, zorder=5)
        sub_g = gpu_d[(gpu_d.dataset == ds) & (gpu_d.budget == "0") & (gpu_d.regime == "orig")]
        diff_g = (sub_g[sub_g["arm"] == "diacuda"].set_index("seed")["macro_f1"]
                  - sub_g[sub_g["arm"] == "D_ens3"].set_index("seed")["macro_f1"]).dropna()
        mg, cg = mean_ci95(diff_g)
        ax2.errorbar(mg, yi - dy, xerr=cg, fmt="s", color=TEAL, mfc="white", mec=TEAL, mew=0.9,
                     ms=3.6 * _K, elinewidth=1.2, capsize=0, zorder=5)
        if ds == "vsmec":
            ax2.text(mg - cg - 0.004, yi - dy, f"{sgn(mg, 3)}*", va="center", ha="right", fontsize=fs(6.2),
                     color=INK, fontweight="bold")
    style_ax(ax2, "x", left=False)
    ax2.set_yticks(y); ax2.set_yticklabels([lbl for _, lbl in vi_order])
    ax2.set_xlim(-0.155, 0.03); ax2.set_ylim(-0.9, len(vi_order) - 0.4)
    ax2.set_xticks([-0.15, -0.10, -0.05, 0.00])
    ax2.set_xticklabels(["−0.15", "−0.10", "−0.05", "0"])
    ax2.set_xlabel("Paired Δ on clean accented text", loc="right")


def _url_handles() -> list:
    return [
        line_h(VERMILION, "-", "o", lw=1.5, label="Top-6 carrier terms zeroed"),
        line_h(AMBER, (0, (5, 1.4, 1, 1.4)), "s", lw=1.4, ms=3.6, label="<url> zeroed"),
        line_h(BLUE, (0, (4, 1.6)), "^", lw=1.3, label="Unmodified Opus+Astra"),
        line_h(GRAY, (0, (1, 1.4)), "d", lw=1.2, label="Random BoW"),
    ]


def _shift_handles() -> list:
    return [
        line_h(TEAL, "-", "o", lw=1.7, label="Neon distil (GPU)"),
        line_h(TEAL, (0, (1, 1.4)), "D", mfc="white", lw=1.3, ms=3.6, label="Neon BoW (CPU)"),
        line_h(BLUE, (0, (1, 1.4)), "s", mfc="white", lw=1.3, ms=3.6, label="Opus+Astra BoW (CPU)"),
        line_h(GRAY, (0, (4, 1.6)), "^", lw=1.2, label="Plain PhoBERT (GPU)"),
        line_h(GRAY_LIGHT, (0, (1, 1.4)), "v", lw=1.2, label="Random BoW (CPU)"),
    ]


def _plot_url_and_shift_panels(ax1, ax2) -> None:
    u_df = _load_url_edit_from_csv()
    main_df = pd.read_csv(RESULTS / "main.csv"); main_df["budget"] = main_df["budget"].astype(str)
    b_lbls = u_df["budget"].tolist()
    rand_pr = [np.nan] + [
        float(main_df[(main_df["dataset"] == "vi_sms") & (main_df["scheme"] == "official") &
                      (main_df["arm"] == "random") & (main_df["budget"] == b)].groupby("seed")["pr_auc"].mean().mean())
        for b in b_lbls[1:]
    ]

    xu = np.arange(len(b_lbls))
    ax1.fill_between(xu, u_df["base_pr"], u_df["no_w6_pr"], color=TINT_RED, zorder=1)
    for ys_, xs_, h in zip([u_df["no_w6_pr"], u_df["no_url_pr"], u_df["base_pr"], rand_pr[1:]],
                           [xu, xu, xu, xu[1:]], _url_handles()):
        ax1.plot(xs_, ys_, color=h.get_color(), ls=h.get_linestyle(), marker=h.get_marker(), lw=h.get_linewidth(),
                 ms=h.get_markersize() * _K, mec="white", mew=0.5, zorder=5 if h.get_color() == VERMILION else 4)

    d_url0 = u_df.loc[0, "no_url_delta"]
    d_w60 = u_df.loc[0, "no_w6_pr"] - u_df.loc[0, "base_pr"]
    ax1.annotate(f"at 0 labels: {sgn(d_url0, 3)}* (<url>),\n{sgn(d_w60, 3)} (top-6)",
                 xy=(0.08, (u_df.loc[0, "no_w6_pr"] + u_df.loc[0, "base_pr"]) / 2), xytext=(0.80, 0.405),
                 fontsize=fs(FS_NOTE), color=INK, va="center", linespacing=1.25,
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=2, shrinkB=1))
    ax1.text(0.03, 0.965, "the same edits lower Macro-F1 in\n17/18 split × budget cells", transform=ax1.transAxes,
             ha="left", va="top", fontsize=fs(FS_NOTE), color=MUTED, linespacing=1.25)

    style_ax(ax1, "y")
    ax1.set_xticks(xu); ax1.set_xticklabels(b_lbls)
    ax1.set_xlim(-0.3, len(b_lbls) - 0.7); ax1.set_ylim(0.34, 0.99)
    ax1.set_xlabel("Human labels (VI SMS, official split)")
    ax1.set_ylabel("PR-AUC")

    # Panel (b): collection-batch shift inertia (heldout_batch), 95% CI bars
    comp = pd.read_csv(RESULTS / "p5_comp.csv"); comp["budget"] = comp["budget"].astype(str)
    lf = pd.read_csv(RESULTS / "p5_vi_sms_leakfree_distill.csv"); lf["budget"] = lf["budget"].astype(str)
    cb = ["0", "8", "64", "256", "all"]
    xc = np.arange(len(cb))
    hb_c = comp[(comp.dataset == "vi_sms") & (comp.scheme == "heldout_batch")]
    hb_o = main_df[(main_df.dataset == "vi_sms") & (main_df.scheme == "heldout_batch")]
    hb_lf = lf[lf.scheme == "heldout_batch"]

    def mc_list(df, arm_col, arm_val, buds, per_seed=True):
        ms, cs = [], []
        for b in buds:
            sub = df[(df[arm_col] == arm_val) & (df["budget"] == b)]
            m, c = mean_ci95(sub.groupby("seed")["macro_f1"].mean() if per_seed else sub["macro_f1"])
            ms.append(m); cs.append(c)
        return np.array(ms), np.array(cs)

    std_m, std_c = mc_list(hb_c, "group", "neon_std", cb)
    w2f_m, w2f_c = mc_list(hb_o, "arm", "written", cb)
    rnd_m, rnd_c = mc_list(hb_o, "arm", "random", cb[1:])
    dn_m, dn_c = mc_list(hb_lf, "arm", "D_neon", ["0", "64", "256"], per_seed=False)
    pe_m, pe_c = mc_list(hb_lf, "arm", "E", ["64", "256"], per_seed=False)

    series = [(np.array([0, 2, 3]), dn_m, dn_c, -0.10), (xc, std_m, std_c, -0.05), (xc, w2f_m, w2f_c, 0.0),
              (np.array([2, 3]), pe_m, pe_c, +0.05), (xc[1:], rnd_m, rnd_c, +0.10)]
    for (xs_i, ym, yc, dx), h in zip(series, _shift_handles()):
        col = h.get_color()
        ax2.errorbar(xs_i + dx, ym, yerr=yc, fmt="none", ecolor=col, elinewidth=0.8, capsize=0, alpha=0.8, zorder=3)
        ax2.plot(xs_i + dx, ym, color=col, ls=h.get_linestyle(), marker=h.get_marker(), lw=h.get_linewidth(),
                 ms=h.get_markersize() * _K, mfc=h.get_markerfacecolor(), mec=h.get_markeredgecolor(),
                 mew=h.get_markeredgewidth(), zorder=6 if (col == TEAL and h.get_linestyle() == "-") else 4)

    ax2.text(4.14, std_m[-1], f"{std_m[-1]:.3f}", va="center", ha="left", fontsize=fs(6.2), color=INK, fontweight="bold")
    ax2.text(4.0, 0.455, "Neon BoW stays near chance\neven with all labels", va="top", ha="right",
             fontsize=fs(FS_NOTE), color=MUTED, linespacing=1.2)
    ax2.text(3.0, dn_m[-1] + 0.022, f"{dn_m[-1]:.3f}*", va="bottom", ha="center", fontsize=fs(6.2), color=INK,
             fontweight="bold")

    style_ax(ax2, "y")
    ax2.set_xticks(xc); ax2.set_xticklabels(cb)
    ax2.set_xlim(-0.3, 4.62); ax2.set_ylim(0.32, 1.03)
    ax2.set_xlabel("Human labels (VI SMS, batch-shift split)")
    ax2.set_ylabel("Macro-F1 (±95% CI)")


def make_figA2_and_slide_vi_diag() -> None:
    def url_shift(stem: str, W: float, H: float) -> None:
        fig = new_fig(W, H)
        hh, bot = head_h(3), 0.36 * _K
        half = W / 2
        ax1 = add_ax(fig, 0.44, bot, half - 0.44 - 0.20, H - hh - bot)
        ax2 = add_ax(fig, half + 0.56, bot, half - 0.56 - 0.06, H - hh - bot)
        _plot_url_and_shift_panels(ax1, ax2)
        header(fig, 0.0, "(a) Editing W₁ lifts official PR-AUC", _url_handles())
        header(fig, half + 0.12, "(b) Distilled PhoBERT overcomes batch shift", _shift_handles())
        save_both(fig, stem)

    set_mode(False)
    url_shift("figA2_vi_diagnostics", PAPER_W, 2.72)

    set_mode(True)
    url_shift("figS_sms_failure", SLIDE_W, 2.42)

    W, H = SLIDE_W, 2.42
    fig = new_fig(W, H)
    hh, bot = head_h(2), 0.38
    ax1 = add_ax(fig, 0.42, bot + 0.08, 2.72, H - hh - bot - 0.08)
    ax2 = add_ax(fig, 4.06, bot, W - 4.06 - 0.08, H - hh - bot)
    _plot_diac_panels(ax1, ax2)
    header(fig, 0.0, "(a) Zero-label recovery on unaccented text", _diac_bar_handles())
    header(fig, 3.40, "(b) Cost on clean accented text", _diac_ci_handles(), ncol=1)
    save_both(fig, "figS_vi_diac")
    set_mode(False)


# =============================================================================
# APPENDIX FIG A3 (+ slide copy): label efficiency and build-cost equivalence
# Spend and crossing points are computed from llm_costs.csv and the JSON logs.
# =============================================================================
def _compute_csv_economics():
    """Write cost, 500-text pool cost and direct API $/1k from llm_costs.csv and JSON logs."""
    usd = pd.read_csv(RESULTS / "llm_costs.csv").set_index("agent")

    def write_cost(name: str) -> float:
        recs = [json.loads(f.read_text(encoding="utf-8")) for f in (WRITES / name).glob("*_[0-9]*.json")]
        per_llm = []
        for llm in ("opus", "astra"):
            mine = [r for r in recs if r["llm"] == llm]
            per_llm.append(sum(usd.loc[r["agent"], "usd"] for r in mine) / sum(r["status"] == "ok" for r in mine))
        return float(np.mean(per_llm))

    def pool_cost(name: str) -> float:
        per_llm: dict[str, float] = {}
        for f in sorted((LLM_DIR / name).glob("label_*_*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            per_llm[r["llm"]] = per_llm.get(r["llm"], 0.0) + float(usd.loc[r["agent"], "usd"])
        return float(np.mean(list(per_llm.values())))

    def direct_per_1k(name: str) -> float:
        vals = []
        for f in sorted((LLM_DIR / name).glob("direct_*_*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            if r["status"] == "ok":
                vals.append(1000.0 * float(usd.loc[r["agent"], "usd"]) / r["n"])
        return float(np.mean(vals))

    return {
        "vsfc_write": write_cost("vsfc_topic"),
        "dbp_write": write_cost("dbpedia14"),
        "sms_pool": pool_cost("vi_sms"),
        "sms_d1k": direct_per_1k("vi_sms"),
        "dbp_d1k": direct_per_1k("dbpedia14"),
        "vsfc_d1k": direct_per_1k("vsfc_topic"),
    }


def make_figA3_budget_cost(stem: str = "figA3_budget_cost", W: float = PAPER_W, H: float = 2.72) -> None:
    m_bow = pd.concat([pd.read_csv(RESULTS / "main.csv"), pd.read_csv(RESULTS / "main_ext.csv")], ignore_index=True)
    m_bow = m_bow[m_bow["scheme"] == "official"].copy()
    m_bow["budget_s"] = m_bow["budget"].astype(str)
    cpu_b = [0, 8, 16, 32, 64, 128, 256, 512]
    b_to_x = {b: i for i, b in enumerate(cpu_b)}

    rand_y = [float(m_bow[(m_bow["budget_s"] == str(b)) & (m_bow["arm"] == "random")].groupby("dataset")["macro_f1"].mean().reindex(DS9_KEYS).mean()) for b in cpu_b]
    wr_y = [float(m_bow[(m_bow["budget_s"] == str(b)) & (m_bow["arm"] == "written")].groupby("dataset")["macro_f1"].mean().reindex(DS9_KEYS).mean()) for b in cpu_b]

    df_hy = pd.read_csv(RESULTS / "hybrid.csv")
    df_d0 = pd.read_csv(RESULTS / "distill.csv")
    df_ext = pd.read_csv(RESULTS / "p4_t11_ext.csv")
    df_b77 = pd.read_csv(RESULTS / "p4_b77_fix.csv")
    df_hlr = pd.read_csv(RESULTS / "p4_b77_headlr.csv")
    df_3f = pd.read_csv(RESULTS / "p5_distill_3fam.csv")

    e_all = pd.concat([df_hy[df_hy["arm"] == "E"][["dataset", "budget", "seed", "macro_f1"]],
                       df_ext[df_ext["arm"] == "E"][["dataset", "budget", "seed", "macro_f1"]]], ignore_index=True)
    d_all = pd.concat([df_d0[df_d0["arm"] == "D"][["dataset", "budget", "seed", "macro_f1"]],
                       df_ext[df_ext["arm"] == "D"][["dataset", "budget", "seed", "macro_f1"]]], ignore_index=True)

    plain_x = [b_to_x[b] for b in [16, 64, 256]]
    plain_y = [float(np.mean([
        df_hlr[(df_hlr["budget"] == b) & (df_hlr["arm"] == "E_hlr")]["macro_f1"].mean() if d == "banking77"
        else e_all[(e_all["dataset"] == d) & (e_all["budget"] == b)]["macro_f1"].mean()
        for d in DS9_KEYS
    ])) for b in [16, 64, 256]]

    dist_x = [b_to_x[b] for b in [0, 16, 64, 256]]
    dist_y = [float(np.mean([
        df_b77[(df_b77["budget"] == b) & (df_b77["arm"] == ("D_b77" if b == 0 else ("D_b77_kl" if b in (16, 64) else "D_b77_plain")))]["macro_f1"].mean()
        if d == "banking77"
        else d_all[(d_all["dataset"] == d) & (d_all["budget"] == b)]["macro_f1"].mean()
        for d in DS9_KEYS
    ])) for b in [0, 16, 64, 256]]
    dneon_y = [float(df_3f[(df_3f["arm"] == "D_neon") & (df_3f["budget"] == b)].groupby("dataset")["macro_f1"].mean().reindex(DS9_KEYS).mean()) for b in [0, 16, 64, 256]]

    econ = _compute_csv_economics()

    fig = new_fig(W, H)
    hh, bot = head_h(4), 0.36 * _K
    half = W / 2
    ax1 = add_ax(fig, 0.44, bot, half - 0.44 - 0.20, H - hh - bot)
    ax2 = add_ax(fig, half + 0.56, bot, half - 0.56 - 0.12, H - hh - bot)

    # ---- (a) 9-set label efficiency ---------------------------------------
    x_pos = np.arange(len(cpu_b))
    handles_a = [
        line_h(TEAL, "-", "o", lw=1.7, label="Neon distil (GPU)"),
        line_h(BLUE, "-", "s", lw=1.3, ms=3.6, label="Opus+Astra distil (GPU)"),
        line_h(BLUE, (0, (1, 1.4)), "D", mfc="white", lw=1.3, ms=3.4, label="Written BoW (CPU)"),
        line_h(GRAY, (0, (4, 1.6)), "^", lw=1.2, label="Plain BERT (GPU)"),
        line_h(GRAY_LIGHT, (0, (1, 1.4)), "v", lw=1.2, label="Random BoW (CPU)"),
    ]
    ax1.axvspan(-0.4, 4.4, color=BAND, zorder=0)
    ax1.text(2.0, 0.965, "0–64 labels", transform=ax1.get_xaxis_transform(), ha="center", va="top",
             fontsize=fs(5.8), color=MUTED)
    ax1.plot([0, 7], [wr_y[0]] * 2, color=BLUE, ls=(0, (1, 2.4)), lw=0.6, zorder=2)
    for xs_, ys_, h in zip([dist_x, dist_x, x_pos, plain_x, x_pos], [dneon_y, dist_y, wr_y, plain_y, rand_y], handles_a):
        col = h.get_color()
        ax1.plot(xs_, ys_, color=col, ls=h.get_linestyle(), marker=h.get_marker(), lw=h.get_linewidth(),
                 ms=h.get_markersize() * _K, mfc=h.get_markerfacecolor(), mec=h.get_markeredgecolor(),
                 mew=h.get_markeredgewidth(), zorder=6 if col == TEAL else 4)
    ax1.text(-0.2, dneon_y[0] + 0.03, f"{dneon_y[0]:.3f}", ha="left", va="bottom", fontsize=fs(6.2), color=INK,
             fontweight="bold")
    ax1.annotate("", xy=(7.22, rand_y[-1]), xytext=(7.22, wr_y[0]),
                 arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=5))
    ax1.text(7.3, 0.30, f"written BoW at 0 labels ({wr_y[0]:.3f}) beats\nrandom init at 512 labels ({rand_y[-1]:.3f})",
             ha="right", va="top", fontsize=fs(FS_NOTE), color=INK, linespacing=1.25)
    style_ax(ax1, "y")
    ax1.set_xticks(x_pos); ax1.set_xticklabels([str(b) for b in cpu_b])
    ax1.set_xlim(-0.4, 7.4); ax1.set_ylim(0.12, 0.88)
    ax1.set_xlabel("Human labelled examples")
    ax1.set_ylabel("9-set mean Macro-F1")
    header(fig, 0.0, "(a) Label efficiency, CPU and single GPU", handles_a)

    # ---- (b) spend vs. direct API -----------------------------------------
    msgs = np.linspace(0, 2000, 250)
    bx_dbp = econ["dbp_write"] / (econ["dbp_d1k"] / 1000.0)
    bx_vsfc = econ["vsfc_write"] / (econ["vsfc_d1k"] / 1000.0)
    bx_sms = econ["sms_pool"] / (econ["sms_d1k"] / 1000.0)
    handles_b = [
        line_h(AMBER, "-", lw=1.5, label=f"Direct API, VI SMS (\\${econ['sms_d1k']:.2f}/1k)"),
        line_h(AMBER, (0, (4, 1.6)), lw=1.3, label=f"Direct API, VSFC (\\${econ['vsfc_d1k']:.2f}/1k)"),
        line_h(GRAY, (0, (1, 1.4)), lw=1.3, label=f"500-text pseudo-labels, SMS (\\${econ['sms_pool']:.2f}, exports 500 raw texts)"),
        line_h(BLUE, "-", lw=1.7, label=f"Offline write, VSFC (\\${econ['vsfc_write']:.2f}, 0 raw docs)"),
    ]
    ax2.plot(msgs, msgs * econ["sms_d1k"] / 1000.0, color=AMBER, lw=1.5, zorder=4)
    ax2.plot(msgs, msgs * econ["vsfc_d1k"] / 1000.0, color=AMBER, lw=1.3, ls=(0, (4, 1.6)), zorder=4)
    ax2.axhline(econ["sms_pool"], color=GRAY, lw=1.3, ls=(0, (1, 1.4)), zorder=3)
    ax2.axhline(econ["vsfc_write"], color=BLUE, lw=1.7, zorder=5)
    ax2.scatter([bx_dbp, bx_vsfc], [econ["dbp_write"], econ["vsfc_write"]], s=22 * _K, color=BLUE,
                edgecolor="white", lw=0.7, zorder=7)
    ax2.scatter([bx_sms], [econ["sms_pool"]], s=22 * _K, color=GRAY, edgecolor="white", lw=0.7, zorder=7)

    # One note in the empty upper-left corner names the three crossings, so no
    # label has to sit on top of the lines that meet near the origin.
    ax2.text(0.03, 0.965, "Dots mark where direct-API spend reaches\n"
             f"the one-off cost: {int(round(bx_dbp))} msgs (DBpedia-14),\n"
             f"{int(round(bx_vsfc))} (VSFC), {int(round(bx_sms))} (pseudo-label pool)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=fs(FS_NOTE), color=TEXT, linespacing=1.25)
    style_ax(ax2, "y")
    ax2.set_xlim(0, 2000); ax2.set_ylim(0, 3.1)
    ax2.set_xlabel("Messages classified (Opus + Astra billing)")
    ax2.set_ylabel("Measured API spend (USD)")
    header(fig, half + 0.12, "(b) Spend vs. direct API (not F1-matched)", handles_b, ncol=1)
    save_both(fig, stem)


def main() -> None:
    set_mode(False)
    make_fig1()
    make_fig2()
    make_slide_neurons()
    make_fig3_and_slide_cpu()
    forest_rows = make_fig4_and_slide_gpu()
    make_figA1_learning_curves()
    make_figA2_and_slide_vi_diag()
    make_figA3_budget_cost()

    # Slide-sized copies of the three paper figures the deck reuses
    set_mode(True)
    make_fig1("figS_audit", SLIDE_W, 2.42)
    make_figA1_learning_curves("figS_learning_curves", SLIDE_W, 2.62)
    make_figA3_budget_cost("figS_budget_cost", SLIDE_W, 2.42)
    set_mode(False)

    print("\n=== VERIFIED TABLE A2 (D_neon - MLM @16, Banking77 uses M1k_hlr) ===")
    for r in forest_rows:
        print(f"  {r['dataset']:10s} delta={r['mean']:+.3f} | "
              f"seed(df=5) +/-{r['ci_seed']:.3f} p={r['p_seed']:.4f} pH={r['p_holm_seed']:.4f} | "
              f"draft(df=2) +/-{r['ci_draft']:.3f} p={r['p_draft']:.4f} pH={r['p_holm_draft']:.4f}")
    n_s = sum(1 for r in forest_rows if r["mean"] > 0 and r["p_holm_seed"] < 0.05)
    n_dn = sum(1 for r in forest_rows if r["mean"] > 0 and r["p_draft"] < 0.05)
    n_dh = sum(1 for r in forest_rows if r["mean"] > 0 and r["p_holm_draft"] < 0.05)
    print(f"Summary: seed Holm={n_s}/9 | draft nominal={n_dn}/9 | draft Holm={n_dh}/9")
    print(f"\nAll 18 figures regenerated in {OUT}")


if __name__ == "__main__":
    main()
