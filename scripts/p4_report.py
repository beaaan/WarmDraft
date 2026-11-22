"""Part 4 confirmatory verdicts, diagnostic tables, and figures (PREREG part 4).

Reads frozen Parts 1-3 CSVs from `results/` and Part 4 CSVs from `--p4-dir` (default: `results/`).
Writes `reports/part4.md` (under `--out-dir`, default: repo root) and 3 figures under
`reports/figures/p4_*.png` unless `--no-figs` is passed.

Every confirmatory verdict uses exact paired Student-t 95% CIs (`df = n-1`) as registered in
`docs/PREREG.md` (Part 4), with Holm-Bonferroni corrected counts reported alongside.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p4_perturb import holm_bonferroni, paired_t_ci
from warmdraft import data

NEW_DATASETS = ("vsfc_topic", "vsmec", "vihsd", "banking77", "dbpedia14")
ORIG_PANELS = [
    ("vi_sms", "official"),
    ("vi_sms", "dedup_grouped"),
    ("vi_sms", "heldout_batch"),
    ("vi_ocd", "official"),
    ("sst2", "official"),
    ("ag_news", "official"),
]
ALL_PANELS = ORIG_PANELS + [(d, "official") for d in NEW_DATASETS]
VI_DATASETS = ("vi_sms", "vi_ocd", "vsfc_topic", "vsmec", "vihsd")
AREA_BUDGETS = ("8", "16", "32", "64", "128", "256", "512")


def _fmt_t(diff: np.ndarray | list[float]) -> str:
    m, lo, hi, p = paired_t_ci(diff)
    if np.isnan(m):
        return "—"
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


def _t_pos(diff: np.ndarray | list[float]) -> tuple[bool, float, float]:
    m, lo, hi, p = paired_t_ci(diff)
    return (bool(lo > 0), m, p)


def _holm_pos_count(pvals: list[float], signs_pos: list[bool]) -> int:
    """Conservative directional Holm-Bonferroni count (alpha=0.05; non-positive effects get p=1.0)."""
    eff = [p if pos else 1.0 for p, pos in zip(pvals, signs_pos)]
    return sum(1 for hp in holm_bonferroni(eff) if hp < 0.05)


def _load(p4_dir: Path, name: str) -> pd.DataFrame | None:
    p = p4_dir / name
    if not p.exists():
        p = data.ROOT / "results" / name
    return pd.read_csv(p, dtype={"budget": str}) if p.exists() else None


def _area(s: pd.Series) -> float:
    x = np.log2([int(b) for b in AREA_BUDGETS])
    y = s.reindex(AREA_BUDGETS).to_numpy(dtype=np.float64)
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


# ---------------------------------------------------------------------------
# Section 1: T5c — Default-regularised TF-IDF + LR (C=1.0)
# ---------------------------------------------------------------------------
def sec_t5c(p4_dir: Path) -> tuple[str | None, str]:
    lr_df = _load(p4_dir, "p4_tfidf_reg.csv")
    if lr_df is None:
        return None, ""
    main = pd.concat(
        [
            pd.read_csv(data.ROOT / "results" / "main.csv", dtype={"budget": str}),
            pd.read_csv(data.ROOT / "results" / "main_ext.csv", dtype={"budget": str}),
        ],
        ignore_index=True,
    )
    base = pd.concat(
        [
            pd.read_csv(data.ROOT / "results" / "baselines.csv", dtype={"budget": str}),
            pd.read_csv(data.ROOT / "results" / "p3_baselines_ext.csv", dtype={"budget": str}),
        ],
        ignore_index=True,
    )

    w_ps = main[main.arm == "written"].groupby(["dataset", "scheme", "budget", "seed"])["macro_f1"].mean()
    nb_ps = base[base.model == "tfidf_nb"].groupby(["dataset", "scheme", "budget", "seed"])["macro_f1"].mean()
    lr_old_ps = base[base.model == "tfidf_lr"].groupby(["dataset", "scheme", "budget", "seed"])["macro_f1"].mean()
    lr_c1 = lr_df[lr_df.C == 1.0].groupby(["dataset", "scheme", "budget", "seed"])["macro_f1"].mean()

    rows, pvals, signs = [], [], []
    pass_i, pass_ii = 0, 0
    for name in NEW_DATASETS:
        scheme = "official"
        aw, alr1, alr_old, anb = [], [], [], []
        for s in range(10):
            aw.append(_area(w_ps.loc[(name, scheme)].xs(s, level="seed")))
            alr1.append(_area(lr_c1.loc[(name, scheme)].xs(s, level="seed")))
            alr_old.append(_area(lr_old_ps.loc[(name, scheme)].xs(s, level="seed")))
            anb.append(_area(nb_ps.loc[(name, scheme)].xs(s, level="seed")))
        best_c1 = np.maximum(alr1, anb)
        diff = np.array(aw) - best_c1
        pos, m, p = _t_pos(diff)
        pvals.append(p)
        signs.append(m > 0)
        if pos:
            pass_i += 1
        w0 = float(w_ps.loc[(name, scheme, "0")].mean())
        c1_256 = float(lr_c1.loc[(name, scheme, "256")].mean())
        nb_256 = float(nb_ps.loc[(name, scheme, "256")].mean())
        best_256 = max(c1_256, nb_256)
        if w0 >= best_256:
            pass_ii += 1
        rows.append({
            "dataset": name,
            "area written": round(float(np.mean(aw)), 3),
            "area LR C=10k": round(float(np.mean(alr_old)), 3),
            "area LR C=1.0": round(float(np.mean(alr1)), 3),
            "area NB": round(float(np.mean(anb)), 3),
            "written − best(LR1, NB) [t-CI]": _fmt_t(diff),
            "W@0": round(w0, 3),
            "best(LR1, NB)@256": round(best_256, 3),
        })
    holm_cnt = _holm_pos_count(pvals, signs)
    verdict = "PASS" if (pass_i == 5 and pass_ii >= 4) else "FAIL"

    # Also summarise C sensitivity across all 11 panels at b=64 and b=256
    sens_rows = []
    for name, scheme in ALL_PANELS:
        for b in ("64", "256"):
            wm = float(w_ps.loc[(name, scheme, b)].mean())
            row = {"panel": f"{name} / {scheme}", "budget": b, "written": round(wm, 3)}
            for c_val in (0.1, 1.0, 10.0):
                sub = lr_df[(lr_df.dataset == name) & (lr_df.scheme == scheme) & (lr_df.C == c_val) & (lr_df.budget == b)]
                row[f"LR C={c_val:g}"] = round(float(sub["macro_f1"].mean()), 3)
            row["LR C=10k"] = round(float(lr_old_ps.loc[(name, scheme, b)].mean()), 3)
            sens_rows.append(row)

    md = "\n".join([
        "## T5c. Default-regularised TF-IDF + LR (`C = 1.0`) check",
        "",
        "Pass rule: paired Student-t 95% CI (`df = 9`) of `area(written) − area(max(LR_C1, NB)) > 0` on all 5 extension datasets, and `written@0 ≥ max(LR_C1, NB)@256` on ≥ 4 of 5.",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        f"Verdict: **{verdict}** ((i) {pass_i}/5 positive t-CI, Holm {holm_cnt}/5; (ii) W@0 ≥ best@256 on {pass_ii}/5).",
        "",
        "### Regularisation sensitivity across all 11 panels (`C ∈ {0.1, 1.0, 10.0, 10000}`)",
        "",
        pd.DataFrame(sens_rows).to_markdown(index=False),
        "",
    ])
    return verdict, md


# ---------------------------------------------------------------------------
# Section 2: T12b — Unsupervised MLM domain-adaptation control
# ---------------------------------------------------------------------------
def sec_t12b(p4_dir: Path) -> tuple[str | None, str, pd.DataFrame | None]:
    mlm = _load(p4_dir, "p4_mlm.csv")
    if mlm is None:
        return None, "", None
    hyb = pd.read_csv(data.ROOT / "results" / "hybrid.csv", dtype={"budget": str})
    dis = pd.read_csv(data.ROOT / "results" / "distill.csv", dtype={"budget": str})
    shf = pd.read_csv(data.ROOT / "results" / "distill_shuffled.csv", dtype={"budget": str})

    rows = []
    counts = {"16": 0, "64": 0}
    pvals = {"16": [], "64": []}
    signs = {"16": [], "64": []}
    for name in data.EVAL_DATASETS:
        for b in ("16", "64", "256"):
            m_s = mlm[(mlm.dataset == name) & (mlm.budget == b)].set_index("seed")["macro_f1"]
            d_s = dis[(dis.dataset == name) & (dis.arm == "D") & (dis.budget == b)].set_index("seed")["macro_f1"]
            e_s = hyb[(hyb.dataset == name) & (hyb.arm == "E") & (hyb.budget == b)].set_index("seed")["macro_f1"]
            s_s = shf[(shf.dataset == name) & (shf.arm == "D") & (shf.budget == b)].set_index("seed")["macro_f1"]
            common = sorted(set(m_s.index) & set(d_s.index) & set(e_s.index))
            if not common:
                continue
            dm = d_s.loc[common].to_numpy() - m_s.loc[common].to_numpy()
            me = m_s.loc[common].to_numpy() - e_s.loc[common].to_numpy()
            pos, m_val, p = _t_pos(dm)
            if b in counts:
                if pos:
                    counts[b] += 1
                pvals[b].append(p)
                signs[b].append(m_val > 0)
            rows.append({
                "dataset": name,
                "budget": b,
                "E (plain BERT)": round(float(e_s.loc[common].mean()), 3),
                "S (shuffled)": round(float(s_s.loc[common].mean()), 3) if len(s_s) >= len(common) else np.nan,
                "M (250-step MLM)": round(float(m_s.loc[common].mean()), 3),
                "D (written teacher)": round(float(d_s.loc[common].mean()), 3),
                "D − M [t-CI]": _fmt_t(dm),
                "M − E [t-CI]": _fmt_t(me),
            })
    h16 = _holm_pos_count(pvals["16"], signs["16"]) if len(pvals["16"]) == 9 else 0
    h64 = _holm_pos_count(pvals["64"], signs["64"]) if len(pvals["64"]) == 9 else 0
    complete = len(pvals["16"]) == 9 and len(pvals["64"]) == 9
    verdict = ("PASS" if (counts["16"] >= 5 and counts["64"] >= 5) else "FAIL") if complete else "PARTIAL"
    df_out = pd.DataFrame(rows)
    md = "\n".join([
        "## T12b. Unsupervised MLM domain-adaptation control for T11",
        "",
        "Same 4,000 unlabelled texts and 250 Stage-1 steps as T11, trained with standard 15% dynamic MLM (no teacher logits), then fine-tuned with exact T9 recipe (`M`).",
        "Pass rule: `D − M` has paired Student-t 95% CI (`df = 5`) > 0 on ≥ 5 of 9 datasets at `b = 16` and ≥ 5 of 9 at `b = 64`.",
        "",
        df_out.to_markdown(index=False),
        "",
        f"Verdict: **{verdict}** (`D > M` t-CI at 16: {counts['16']}/9 [Holm {h16}/9]; at 64: {counts['64']}/9 [Holm {h64}/9]).",
        "",
        "![distillation controls](figures/p4_distill_controls.png)",
        "",
    ])
    return verdict, md, df_out


# ---------------------------------------------------------------------------
# Section 3: T10b-R0 — Fair residual stacking on frozen W@0
# ---------------------------------------------------------------------------
def sec_r0(p4_dir: Path) -> tuple[tuple[str, str] | None, str, pd.DataFrame | None]:
    r0 = _load(p4_dir, "p4_residual_r0.csv")
    if r0 is None:
        return None, "", None
    hyb = pd.read_csv(data.ROOT / "results" / "hybrid.csv", dtype={"budget": str})
    dis = pd.read_csv(data.ROOT / "results" / "distill.csv", dtype={"budget": str})

    rows = []
    r0_gt_r_64 = 0
    p_r0_r_64, s_r0_r_64 = [], []
    beats_both = {"16": 0, "64": 0}
    p_both = {"16": [], "64": []}

    for name in data.EVAL_DATASETS:
        for b in ("16", "64", "256"):
            r0_sub = r0[(r0.dataset == name) & (r0.budget == b)].set_index("seed")
            w_s = hyb[(hyb.dataset == name) & (hyb.arm == "W") & (hyb.budget == b)].set_index("seed")["macro_f1"]
            e_s = hyb[(hyb.dataset == name) & (hyb.arm == "E") & (hyb.budget == b)].set_index("seed")["macro_f1"]
            r_s = hyb[(hyb.dataset == name) & (hyb.arm == "R") & (hyb.budget == b)].set_index("seed")["macro_f1"]
            d_s = dis[(dis.dataset == name) & (dis.arm == "D") & (dis.budget == b)].set_index("seed")["macro_f1"]
            common = sorted(set(r0_sub.index) & set(r_s.index))
            if not common:
                continue
            r0_v = r0_sub.loc[common, "macro_f1"].to_numpy()
            w_v, e_v, r_v, d_v = w_s.loc[common].to_numpy(), e_s.loc[common].to_numpy(), r_s.loc[common].to_numpy(), d_s.loc[common].to_numpy()
            pos_r, mr, pr = _t_pos(r0_v - r_v)
            pos_w, _, pw = _t_pos(r0_v - w_v)
            pos_e, _, pe = _t_pos(r0_v - e_v)
            if b == "64":
                if pos_r:
                    r0_gt_r_64 += 1
                p_r0_r_64.append(pr)
                s_r0_r_64.append(mr > 0)
            if b in beats_both:
                if pos_w and pos_e:
                    beats_both[b] += 1
                p_both[b].append(max(pw, pe))
            rows.append({
                "dataset": name,
                "budget": b,
                "W0 train CE": round(float(r0_sub.loc[common, "w0_train_ce"].mean()), 3),
                "W": round(float(w_v.mean()), 3),
                "E": round(float(e_v.mean()), 3),
                "R (T10b leaky)": round(float(r_v.mean()), 3),
                "R0 (fair W@0)": round(float(r0_v.mean()), 3),
                "D (T11)": round(float(d_v.mean()), 3),
                "R0 − R [t-CI]": _fmt_t(r0_v - r_v),
                "R0 − W [t-CI]": _fmt_t(r0_v - w_v),
                "R0 − E [t-CI]": _fmt_t(r0_v - e_v),
                "D − R0 [t-CI]": _fmt_t(d_v - r0_v),
            })
    h_r64 = _holm_pos_count(p_r0_r_64, s_r0_r_64) if len(p_r0_r_64) == 9 else 0
    va = "PASS" if r0_gt_r_64 >= 5 else "FAIL"
    vb = "PASS" if (beats_both["16"] >= 5 and beats_both["64"] >= 5) else "FAIL"
    df_out = pd.DataFrame(rows)
    md = "\n".join([
        "## T10b-R0. Fair residual fine-tuning on frozen zero-label `W@0`",
        "",
        "Replaces T10b's leaky in-sample `W@b` prior (CE 0.013–0.228) with frozen zero-label `W@0` logits.",
        "Pass rules (paired Student-t 95% CI, `df = 5`): **T10b-R0a**: `R0 > R` on ≥ 5/9 at `b = 64`; **T10b-R0b**: `R0` beats both `W` and `E` on ≥ 5/9 at `b = 16` and ≥ 5/9 at `b = 64`.",
        "",
        df_out.to_markdown(index=False),
        "",
        f"Verdict **T10b-R0a** (fixes gradient starvation): **{va}** (`R0 > R` at 64: {r0_gt_r_64}/9, Holm {h_r64}/9).",
        f"Verdict **T10b-R0b** (beats both W and E): **{vb}** (at 16: {beats_both['16']}/9; at 64: {beats_both['64']}/9).",
        "",
    ])
    return (va, vb), md, df_out


# ---------------------------------------------------------------------------
# Section 4: T11-ext — 12-seed expansion (n = 12 seeds + write-clustered check)
# ---------------------------------------------------------------------------
def sec_t11_ext(p4_dir: Path) -> tuple[str | None, str]:
    ext = _load(p4_dir, "p4_t11_ext.csv")
    if ext is None:
        return None, ""
    hyb = pd.read_csv(data.ROOT / "results" / "hybrid.csv", dtype={"budget": str})
    dis = pd.read_csv(data.ROOT / "results" / "distill.csv", dtype={"budget": str})

    # Combine seeds 0..5 + 6..11 into one unified table of arms W, E, D
    orig_we = hyb[hyb.arm.isin(["W", "E"])][["dataset", "budget", "seed", "write", "arm", "macro_f1"]]
    orig_w0 = dis[dis.arm == "W"][["dataset", "budget", "seed", "write", "arm", "macro_f1"]]
    orig_d = dis[dis.arm == "D"][["dataset", "budget", "seed", "write", "arm", "macro_f1"]]
    new_all = ext[["dataset", "budget", "seed", "write", "arm", "macro_f1"]]
    comb = pd.concat([orig_we, orig_w0, orig_d, new_all], ignore_index=True)

    rows = []
    t11a = {"16": 0, "64": 0}
    t11b = {"16": 0, "64": 0}
    t11b_clust = {"16": 0, "64": 0}
    t11c = 0
    t11c_clust = 0
    p_11a, s_11a = {"16": [], "64": []}, {"16": [], "64": []}
    p_11b, s_11b = {"16": [], "64": []}, {"16": [], "64": []}
    p_11c, s_11c = [], []

    for name in data.EVAL_DATASETS:
        sub = comb[comb.dataset == name]
        # D@0 vs W@0
        d0 = sub[(sub.arm == "D") & (sub.budget == "0")].set_index("seed")
        w0 = sub[(sub.arm == "W") & (sub.budget == "0")].set_index("seed")
        c0 = sorted(set(d0.index) & set(w0.index))
        if c0:
            diff0 = d0.loc[c0, "macro_f1"].to_numpy() - w0.loc[c0, "macro_f1"].to_numpy()
            pos0, m0, p0 = _t_pos(diff0)
            if pos0:
                t11c += 1
            p_11c.append(p0)
            s_11c.append(m0 > 0)
            # Write-clustered (average seeds per write first, n=6 writes)
            cl0 = pd.DataFrame({"w": d0.loc[c0, "write"], "diff": diff0}).groupby("w")["diff"].mean().to_numpy()
            if _t_pos(cl0)[0]:
                t11c_clust += 1
            rows.append({
                "dataset": name, "budget": "0", "n_seeds": len(c0),
                "W": round(float(w0.loc[c0, "macro_f1"].mean()), 3),
                "E": np.nan,
                "D": round(float(d0.loc[c0, "macro_f1"].mean()), 3),
                "D − W [t-CI, n=12]": _fmt_t(diff0),
                "D − E [t-CI, n=12]": "—",
                "D − W [clustered, n=6]": _fmt_t(cl0),
            })

        for b in ("16", "64", "256"):
            db = sub[(sub.arm == "D") & (sub.budget == b)].set_index("seed")
            wb = sub[(sub.arm == "W") & (sub.budget == b)].set_index("seed")
            eb = sub[(sub.arm == "E") & (sub.budget == b)].set_index("seed")
            cb = sorted(set(db.index) & set(wb.index) & set(eb.index))
            if not cb:
                continue
            dw = db.loc[cb, "macro_f1"].to_numpy() - wb.loc[cb, "macro_f1"].to_numpy()
            de = db.loc[cb, "macro_f1"].to_numpy() - eb.loc[cb, "macro_f1"].to_numpy()
            pos_w, mw, pw = _t_pos(dw)
            pos_e, me, pe = _t_pos(de)
            cl_w = pd.DataFrame({"w": db.loc[cb, "write"], "diff": dw}).groupby("w")["diff"].mean().to_numpy()
            cl_e = pd.DataFrame({"w": db.loc[cb, "write"], "diff": de}).groupby("w")["diff"].mean().to_numpy()
            if b in t11a:
                if pos_e:
                    t11a[b] += 1
                p_11a[b].append(pe)
                s_11a[b].append(me > 0)
                if pos_w and pos_e:
                    t11b[b] += 1
                p_11b[b].append(max(pw, pe))
                s_11b[b].append((mw > 0) and (me > 0))
                if _t_pos(cl_w)[0] and _t_pos(cl_e)[0]:
                    t11b_clust[b] += 1
            rows.append({
                "dataset": name, "budget": b, "n_seeds": len(cb),
                "W": round(float(wb.loc[cb, "macro_f1"].mean()), 3),
                "E": round(float(eb.loc[cb, "macro_f1"].mean()), 3),
                "D": round(float(db.loc[cb, "macro_f1"].mean()), 3),
                "D − W [t-CI, n=12]": _fmt_t(dw),
                "D − E [t-CI, n=12]": _fmt_t(de),
                "D − W [clustered, n=6]": _fmt_t(cl_w),
            })

    hb16 = _holm_pos_count(p_11b["16"], s_11b["16"]) if len(p_11b["16"]) == 9 else 0
    hb64 = _holm_pos_count(p_11b["64"], s_11b["64"]) if len(p_11b["64"]) == 9 else 0
    hc = _holm_pos_count(p_11c, s_11c) if len(p_11c) == 9 else 0
    ha16 = _holm_pos_count(p_11a["16"], s_11a["16"]) if len(p_11a["16"]) == 9 else 0
    ha64 = _holm_pos_count(p_11a["64"], s_11a["64"]) if len(p_11a["64"]) == 9 else 0
    verdict = "PASS" if (t11b["16"] >= 5 and t11b["64"] >= 5) else "FAIL"

    md = "\n".join([
        "## T11-ext. 12-seed expansion of T11 distillation (`seeds 0–11`)",
        "",
        "Combines original seeds `0–5` with fresh seeds `6–11` (`n = 12`, `df = 11`; each accepted write receives two independent label/pool draws).",
        "Pass rule (`T11b-12`): `D` beats both `W` and `E` under paired Student-t 95% CI (`df = 11`) on ≥ 5 of 9 datasets at `b = 16` and ≥ 5 of 9 at `b = 64`.",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        f"- **T11b-12 verdict:** **{verdict}** (`D > both` t-CI at 16: {t11b['16']}/9 [Holm {hb16}/9, write-clustered {t11b_clust['16']}/9]; at 64: {t11b['64']}/9 [Holm {hb64}/9, write-clustered {t11b_clust['64']}/9]).",
        f"- **T11a-12 (`D > E`):** at 16: {t11a['16']}/9 (Holm {ha16}/9); at 64: {t11a['64']}/9 (Holm {ha64}/9).",
        f"- **T11c-12 (`D@0 > W@0`):** {t11c}/9 (Holm {hc}/9; write-clustered `n = 6` writes: {t11c_clust}/9).",
        "",
    ])
    return verdict, md


# ---------------------------------------------------------------------------
# Section 5: T11-B77 — Banking77 77-class distillation diagnosis & fix
# ---------------------------------------------------------------------------
def sec_b77(p4_dir: Path) -> tuple[tuple[str, str] | None, str, pd.DataFrame | None]:
    b77 = _load(p4_dir, "p4_b77_fix.csv")
    if b77 is None:
        return None, "", None
    hyb = pd.read_csv(data.ROOT / "results" / "hybrid.csv", dtype={"budget": str})
    dis = pd.read_csv(data.ROOT / "results" / "distill.csv", dtype={"budget": str})
    hyb_b = hyb[hyb.dataset == "banking77"]
    dis_b = dis[dis.dataset == "banking77"]

    rows = []
    # b = 0
    w0 = b77[(b77.arm == "W0") & (b77.budget == "0")].set_index("seed")["macro_f1"]
    d0_old = dis_b[(dis_b.arm == "D") & (dis_b.budget == "0")].set_index("seed")["macro_f1"]
    d0_new = b77[(b77.arm == "D_b77") & (b77.budget == "0")].set_index("seed")["macro_f1"]
    c0 = sorted(set(w0.index) & set(d0_new.index))
    va = "PASS" if _t_pos(d0_new.loc[c0].to_numpy() - w0.loc[c0].to_numpy())[0] else "FAIL"
    rows.append({
        "budget": "0",
        "W": round(float(w0.loc[c0].mean()), 3),
        "E (plain BERT)": np.nan,
        "D (T11 orig)": round(float(d0_old.loc[c0].mean()), 3),
        "D_b77 (plain FT)": round(float(d0_new.loc[c0].mean()), 3),
        "D_b77 (KL replay)": round(float(d0_new.loc[c0].mean()), 3),
        "D_b77 − W [t-CI]": _fmt_t(d0_new.loc[c0].to_numpy() - w0.loc[c0].to_numpy()),
        "KL − Plain [t-CI]": "—",
    })

    ok_16, ok_64, ok_kl = False, False, False
    for b in ("16", "64", "256"):
        wb = hyb_b[(hyb_b.arm == "W") & (hyb_b.budget == b)].set_index("seed")["macro_f1"]
        eb = hyb_b[(hyb_b.arm == "E") & (hyb_b.budget == b)].set_index("seed")["macro_f1"]
        d_old = dis_b[(dis_b.arm == "D") & (dis_b.budget == b)].set_index("seed")["macro_f1"]
        dp = b77[(b77.arm == "D_b77_plain") & (b77.budget == b)].set_index("seed")["macro_f1"]
        dk = b77[(b77.arm == "D_b77_kl") & (b77.budget == b)].set_index("seed")["macro_f1"]
        cb = sorted(set(wb.index) & set(dp.index) & set(dk.index))
        diff_w = dk.loc[cb].to_numpy() - wb.loc[cb].to_numpy()
        diff_kl = dk.loc[cb].to_numpy() - dp.loc[cb].to_numpy()
        if b == "16":
            ok_16 = _t_pos(diff_w)[0]
            ok_kl = _t_pos(diff_kl)[0]
        elif b == "64":
            ok_64 = _t_pos(diff_w)[0]
        rows.append({
            "budget": b,
            "W": round(float(wb.loc[cb].mean()), 3),
            "E (plain BERT)": round(float(eb.loc[cb].mean()), 3),
            "D (T11 orig)": round(float(d_old.loc[cb].mean()), 3),
            "D_b77 (plain FT)": round(float(dp.loc[cb].mean()), 3),
            "D_b77 (KL replay)": round(float(dk.loc[cb].mean()), 3),
            "D_b77 − W [t-CI]": _fmt_t(diff_w),
            "KL − Plain [t-CI]": _fmt_t(diff_kl),
        })
    vb = "PASS" if (ok_16 and ok_64 and ok_kl) else "FAIL"
    df_out = pd.DataFrame(rows)
    md = "\n".join([
        "## T11-B77. Diagnosing and fixing 77-class distillation collapse on Banking77",
        "",
        "Stage 1: 1,000 steps, head LR `1e-3`, backbone LR `3e-5`, temperature `T = 2.0`. Stage 2 compares plain T9 fine-tuning (`D_b77_plain`) vs unlabelled KL-anchor replay (`D_b77_kl`).",
        "Pass rules (`df = 5` t-CI): **T11-B77a**: `D_b77@0 > W@0`; **T11-B77b**: `D_b77_kl > W` at both 16 and 64, and `D_b77_kl@16 > D_b77_plain@16`.",
        "",
        df_out.to_markdown(index=False),
        "",
        f"Verdicts: **T11-B77a = {va}**, **T11-B77b = {vb}**.",
        "",
        "![banking77 and residual](figures/p4_b77_and_r0.png)",
        "",
    ])
    return (va, vb), md, df_out


# ---------------------------------------------------------------------------
# Section 6: T14 — ViHSD clean (deduplicated & conflict-free) test sensitivity
# ---------------------------------------------------------------------------
def sec_t14(p4_dir: Path) -> tuple[str | None, str]:
    df = _load(p4_dir, "p4_vihsd_clean.csv")
    if df is None:
        return None, ""
    rows = []
    bow = df[df.source == "bow"].groupby(["arm", "budget", "seed"])[["full_f1", "clean_f1"]].mean()
    bow_ok = True
    for b in ("8", "16", "64", "256", "all"):
        w = bow.loc[("written", b)]
        r = bow.loc[("random", b)]
        lr1 = bow.loc[("tfidf_lr_c1", b)]
        df_full = w["full_f1"].to_numpy() - r["full_f1"].to_numpy()
        df_clean = w["clean_f1"].to_numpy() - r["clean_f1"].to_numpy()
        if b in ("8", "16", "64", "256") and not _t_pos(df_clean)[0]:
            bow_ok = False
        rows.append({
            "comparison": f"written vs random @ {b}",
            "full F1 (A / B)": f"{w['full_f1'].mean():.3f} / {r['full_f1'].mean():.3f}",
            "clean F1 (A / B)": f"{w['clean_f1'].mean():.3f} / {r['clean_f1'].mean():.3f}",
            "clean Δ [t-CI]": _fmt_t(df_clean),
            "clean LR C=1.0": round(float(lr1["clean_f1"].mean()), 3),
        })

    # Encoders: D vs E at 16, 64, 256
    hyb_e = df[(df.source == "hybrid") & (df.arm == "E")].set_index(["budget", "seed"])
    dis_d = df[(df.source == "distill") & (df.arm == "D")].set_index(["budget", "seed"])
    enc_ok = False
    for b in ("16", "64", "256"):
        if b in hyb_e.index.get_level_values(0) and b in dis_d.index.get_level_values(0):
            e_sub = hyb_e.loc[b]
            d_sub = dis_d.loc[b]
            c = sorted(set(e_sub.index) & set(d_sub.index))
            dc = d_sub.loc[c, "clean_f1"].to_numpy() - e_sub.loc[c, "clean_f1"].to_numpy()
            if b == "64":
                enc_ok = _t_pos(dc)[0]
            rows.append({
                "comparison": f"D vs E @ {b}",
                "full F1 (A / B)": f"{d_sub.loc[c, 'full_f1'].mean():.3f} / {e_sub.loc[c, 'full_f1'].mean():.3f}",
                "clean F1 (A / B)": f"{d_sub.loc[c, 'clean_f1'].mean():.3f} / {e_sub.loc[c, 'clean_f1'].mean():.3f}",
                "clean Δ [t-CI]": _fmt_t(dc),
                "clean LR C=1.0": np.nan,
            })

    verdict = "PASS" if (bow_ok and enc_ok) else "FAIL"
    md = "\n".join([
        "## T14. ViHSD deduplicated and conflict-free test sensitivity",
        "",
        "Excludes test texts appearing verbatim (after normalisation) in train (12.0%) or having conflicting labels across train/test.",
        "Pass rule: on the clean ViHSD test mask, `written > random` at `8, 16, 64, 256` (`df = 9` t-CI) AND `D@64 > E@64` (`df = 5` t-CI).",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        f"Verdict: **{verdict}**.",
        "",
    ])
    return verdict, md


# ---------------------------------------------------------------------------
# Section 7: T16 — VI SMS <url> causal ablation, prior regularisation & Rule S2
# ---------------------------------------------------------------------------
def sec_t16(p4_dir: Path) -> tuple[str | None, str, pd.DataFrame | None]:
    df = _load(p4_dir, "p4_prior_reg.csv")
    if df is None:
        return None, "", None
    u = df[df["mode"] == "url"].groupby(["scheme", "variant", "budget", "seed"])[["macro_f1", "pr_auc", "recall_at_5fpr"]].mean()

    url_rows = []
    ok8, ok64 = False, False
    for scheme in ("official", "dedup_grouped", "heldout_batch"):
        for b in ("0", "8", "16", "64", "256", "all"):
            base = u.loc[(scheme, "written_base", b)]
            nurl = u.loc[(scheme, "no_url", b)]
            nw6 = u.loc[(scheme, "no_wrong6", b)]
            d_pr = nurl["pr_auc"].to_numpy() - base["pr_auc"].to_numpy()
            d_r5 = nurl["recall_at_5fpr"].to_numpy() - base["recall_at_5fpr"].to_numpy()
            d_f1 = nurl["macro_f1"].to_numpy() - base["macro_f1"].to_numpy()
            if scheme == "official" and b == "8":
                ok8 = _t_pos(d_pr)[0]
            if scheme == "official" and b == "64":
                ok64 = _t_pos(d_pr)[0]
            url_rows.append({
                "split": scheme,
                "budget": b,
                "base PR-AUC": round(float(base["pr_auc"].mean()), 3),
                "no_url PR-AUC": round(float(nurl["pr_auc"].mean()), 3),
                "no_wrong6 PR-AUC": round(float(nw6["pr_auc"].mean()), 3),
                "no_url − base PR-AUC [t-CI]": _fmt_t(d_pr),
                "base r@5%": round(float(base["recall_at_5fpr"].mean()), 3),
                "no_url r@5%": round(float(nurl["recall_at_5fpr"].mean()), 3),
                "no_wrong6 r@5%": round(float(nw6["recall_at_5fpr"].mean()), 3),
                "no_url − base F1": f"{d_f1.mean():+.3f}",
            })
    verdict = "PASS" if (ok8 and ok64) else "FAIL"

    # Prior regularisation summary across all 11 panels
    pr = df[df["mode"] == "prior_reg"].groupby(["dataset", "scheme", "variant", "budget", "seed"])["macro_f1"].mean()
    pr_rows = []
    for name, scheme in ALL_PANELS:
        for b in ("16", "64", "256"):
            base = pr.loc[(name, scheme, "written_base", b)]
            row = {"panel": f"{name} / {scheme}", "budget": b, "base": round(float(base.mean()), 3)}
            for var in ("anchor_0.01", "anchor_0.1", "gentle_x4", "fast_x4"):
                v = pr.loc[(name, scheme, var, b)]
                row[var] = f"{v.mean():.3f} ({(v - base).mean():+.3f})"
            pr_rows.append(row)

    # Rule S2 summary
    s2 = _load(p4_dir, "p4_rule_s2.csv")
    s2_block = ""
    if s2 is not None:
        main = pd.concat(
            [
                pd.read_csv(data.ROOT / "results" / "main.csv", dtype={"budget": str}),
                pd.read_csv(data.ROOT / "results" / "main_ext.csv", dtype={"budget": str}),
            ],
            ignore_index=True,
        )
        m_ps = main.groupby(["dataset", "scheme", "arm", "budget", "seed"])["macro_f1"].mean()
        s2_rows = []
        for name, scheme in ALL_PANELS:
            sub = s2[(s2.dataset == name) & (s2.scheme == scheme)]
            pct_w = float((sub[sub.budget == "16"]["chosen"] == "written").mean()) * 100
            r16 = float(m_ps.loc[(name, scheme, "random", "16")].mean())
            w16 = float(m_ps.loc[(name, scheme, "written", "16")].mean())
            s16 = float(sub[sub.budget == "16"].groupby("seed")["macro_f1"].mean().mean())
            s256 = float(sub[sub.budget == "256"].groupby("seed")["macro_f1"].mean().mean())
            r256 = float(m_ps.loc[(name, scheme, "random", "256")].mean())
            w256 = float(m_ps.loc[(name, scheme, "written", "256")].mean())
            s2_rows.append({
                "panel": f"{name} / {scheme}",
                "Rule S2 picks written": f"{pct_w:.0f}%",
                "F1@16 (R / W / S2)": f"{r16:.3f} / {w16:.3f} / {s16:.3f}",
                "F1@256 (R / W / S2)": f"{r256:.3f} / {w256:.3f} / {s256:.3f}",
            })
        s2_block = "\n".join([
            "### Rule S2: class-safe adaptive selection (`W@0` vs 4-fold random CV on 16 labels)",
            "",
            pd.DataFrame(s2_rows).to_markdown(index=False),
            "",
        ])

    df_url = pd.DataFrame(url_rows)
    md = "\n".join([
        "## T16. VI SMS `<url>` causal ablation, prior regularisation, and class-safe Rule S2",
        "",
        "### T16-url: zeroing `<url>` (and top 6 wrong-sign carrier terms) in written `W1` before training",
        "Pass rule (`T16-url`): on `vi_sms / official`, `no_url` improves `written` **PR-AUC** at both `b = 8` and `b = 64` (paired Student-t 95% CI, `df = 9`, > 0).",
        "",
        df_url.to_markdown(index=False),
        "",
        f"Verdict **T16-url**: **{verdict}**.",
        "",
        "![vi robustness and url ablation](figures/p4_vi_robust_and_url.png)",
        "",
        "### Prior regularisation (`λ ||θ − θ₀||²`, gentle LR, fast unlearning) across 11 panels",
        "",
        pd.DataFrame(pr_rows).to_markdown(index=False),
        "",
        s2_block,
    ])
    return verdict, md, df_url


# ---------------------------------------------------------------------------
# Section 8: T15 — Vietnamese diacritic-stripping, teencode & PhoBERT segmentation
# ---------------------------------------------------------------------------
def sec_t15(p4_dir: Path) -> tuple[str, pd.DataFrame | None]:
    bow = _load(p4_dir, "p4_vi_robust_bow.csv")
    gpu = _load(p4_dir, "p4_vi_robust_gpu.csv")
    seg = _load(p4_dir, "p4_phobert_seg.csv")
    if bow is None and gpu is None and seg is None:
        return "", None

    parts = []
    if bow is not None:
        parts.append(bow.groupby(["dataset", "arm", "budget", "perturb", "seed"])["macro_f1"].mean().reset_index())
    if gpu is not None:
        parts.append(gpu.groupby(["dataset", "arm", "budget", "perturb", "seed"])["macro_f1"].mean().reset_index())
    comb = pd.concat(parts, ignore_index=True) if parts else None

    md_lines = ["## T15. Vietnamese diacritic-stripping, teencode, and PhoBERT segmentation robustness (diagnostic)", ""]
    rob_table = None
    if comb is not None:
        comb["model"] = comb["arm"] + "@" + comb["budget"].astype(str)
        piv = comb.groupby(["dataset", "model", "perturb"])["macro_f1"].mean().unstack("perturb").reset_index()
        if {"orig", "nodiac", "teencode"}.issubset(piv.columns):
            piv["Δ nodiac"] = piv["nodiac"] - piv["orig"]
            piv["Δ teencode"] = piv["teencode"] - piv["orig"]
            piv = piv[["dataset", "model", "orig", "nodiac", "Δ nodiac", "teencode", "Δ teencode"]].round(3)
        rob_table = piv
        md_lines += [piv.to_markdown(index=False), ""]

    if seg is not None:
        hyb = pd.read_csv(data.ROOT / "results" / "hybrid.csv", dtype={"budget": str})
        dis = pd.read_csv(data.ROOT / "results" / "distill.csv", dtype={"budget": str})
        seg_rows = []
        for name in ("vi_sms", "vsfc_topic"):
            for b in ("16", "64"):
                e_py = hyb[(hyb.dataset == name) & (hyb.arm == "E") & (hyb.budget == b)].set_index("seed")["macro_f1"]
                e_no = seg[(seg.dataset == name) & (seg.arm == "E_noseg") & (seg.budget == b)].set_index("seed")["macro_f1"]
                d_py = dis[(dis.dataset == name) & (dis.arm == "D") & (dis.budget == b)].set_index("seed")["macro_f1"]
                d_no = seg[(seg.dataset == name) & (seg.arm == "D_noseg") & (seg.budget == b)].set_index("seed")["macro_f1"]
                c = sorted(set(e_py.index) & set(e_no.index))
                if not c:
                    continue
                seg_rows.append({
                    "dataset": name, "budget": b,
                    "E (pyvi)": round(float(e_py.loc[c].mean()), 3),
                    "E (raw)": round(float(e_no.loc[c].mean()), 3),
                    "E pyvi − raw [t-CI]": _fmt_t(e_py.loc[c].to_numpy() - e_no.loc[c].to_numpy()),
                    "D (pyvi)": round(float(d_py.loc[c].mean()), 3),
                    "D (raw)": round(float(d_no.loc[c].mean()), 3),
                    "D pyvi − raw [t-CI]": _fmt_t(d_py.loc[c].to_numpy() - d_no.loc[c].to_numpy()),
                })
        md_lines += ["### PhoBERT word-segmentation ablation (`pyvi` vs raw whitespace)", "",
                     pd.DataFrame(seg_rows).to_markdown(index=False), ""]

    return "\n".join(md_lines), rob_table


# ---------------------------------------------------------------------------
# Section 9: T13 offline contraction & OOV diagnostic
# ---------------------------------------------------------------------------
def sec_t13_diag(p4_dir: Path) -> str:
    df = _load(p4_dir, "p4_t13_diag.csv")
    if df is None:
        return ""
    g = df.groupby("dataset").agg(
        n_parsed=("n_parsed", "mean"),
        dropped_gt3=("n_dropped_gt3", "sum"),
        contractions=("n_contractions", "sum"),
        oov_test=("oov_test_rate", "mean"),
        in_2k_vocab=("in_2k_vocab_rate", "mean"),
        f1_orig=("f1_orig", "mean"),
        f1_fixed=("f1_contr_fixed", "mean"),
        delta=("delta_contr_fix", "mean"),
    ).reset_index()
    g["oov_test"] = g["oov_test"].map("{:.1%}".format)
    g["in_2k_vocab"] = g["in_2k_vocab"].map("{:.1%}".format)
    g["n_parsed"] = g["n_parsed"].round(1)
    for c in ("f1_orig", "f1_fixed", "delta"):
        g[c] = g[c].round(4)
    return "\n".join([
        "## T13-diag. Offline contraction-fix and vocabulary-OOV decomposition (descriptive)",
        "",
        "Quantifies how many T13 keywords were silently dropped (`>3` tokens), missed via unspaced contractions, or absent from the test set / 2,000-term corpus vocabulary (`W@0`'s vocab).",
        "",
        g.to_markdown(index=False),
        "",
    ])


# ---------------------------------------------------------------------------
# Figures (3 clean publication panels)
# ---------------------------------------------------------------------------
def make_figures(out_dir: Path, df_mlm: pd.DataFrame | None, df_b77: pd.DataFrame | None,
                 df_r0: pd.DataFrame | None, df_rob: pd.DataFrame | None, df_url: pd.DataFrame | None) -> None:
    fig_dir = out_dir / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Distillation controls (E vs S vs M(MLM) vs D across 9 datasets at b=16 and b=64)
    if df_mlm is not None and len(df_mlm) >= 18:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
        ds_order = list(data.EVAL_DATASETS)
        x = np.arange(len(ds_order))
        w = 0.2
        arms = [
            ("E (plain BERT)", "C0", "Plain BERT (E)"),
            ("S (shuffled)", "C7", "Shuffled teacher (S)"),
            ("M (250-step MLM)", "C1", "250-step MLM (M)"),
            ("D (written teacher)", "C3", "Written teacher (D)"),
        ]
        for ax, b in zip(axes, ("16", "64")):
            sub = df_mlm[df_mlm.budget == b].set_index("dataset").reindex(ds_order)
            for k, (col, color, lbl) in enumerate(arms):
                ax.bar(x + (k - 1.5) * w, sub[col], width=w, color=color, label=lbl, alpha=0.9)
            ax.set_xticks(x, ds_order, rotation=32, ha="right", fontsize=9)
            ax.set_title(f"Few-shot BERT controls ({b} labels)")
            ax.set_ylabel("Test macro-F1")
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y", alpha=0.3)
        axes[0].legend(fontsize=8.5, loc="upper left", ncol=2)
        fig.tight_layout()
        p = fig_dir / "p4_distill_controls.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print("->", p)

    # Figure 2: Banking77 fix (left) & Fair R0 vs leaky R vs D at b=64 (right)
    if df_b77 is not None or df_r0 is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
        if df_b77 is not None:
            ax = axes[0]
            bx = np.arange(len(df_b77))
            ax.plot(bx, df_b77["W"], "k--o", lw=1.8, label="Written BoW (W)")
            ax.plot(bx, df_b77["D (T11 orig)"], "C7:s", lw=1.6, label="T11 Distill orig (D)")
            ax.plot(bx, df_b77["D_b77 (plain FT)"], "C1-^", lw=1.8, label="B77 fix + plain FT")
            ax.plot(bx, df_b77["D_b77 (KL replay)"], "C3-o", lw=2.2, label="B77 fix + KL replay")
            if not df_b77["E (plain BERT)"].isna().all():
                ax.plot(bx, df_b77["E (plain BERT)"], "C0-d", lw=1.5, label="Plain DistilBERT (E)")
            ax.set_xticks(bx, df_b77["budget"])
            ax.set_xlabel("Labelled examples")
            ax.set_ylabel("Test macro-F1")
            ax.set_title("Banking77 (77 classes): diagnosing & fixing distillation collapse")
            ax.set_ylim(0, 0.85)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="lower right")
        if df_r0 is not None:
            ax = axes[1]
            sub = df_r0[df_r0.budget == "64"].set_index("dataset").reindex(list(data.EVAL_DATASETS))
            rx = np.arange(len(sub))
            w = 0.2
            ax.bar(rx - 1.5 * w, sub["E"], width=w, color="C0", label="Plain BERT (E)")
            ax.bar(rx - 0.5 * w, sub["R (T10b leaky)"], width=w, color="C7", label="Leaky residual (R)")
            ax.bar(rx + 0.5 * w, sub["R0 (fair W@0)"], width=w, color="C2", label="Fair residual (R0)")
            ax.bar(rx + 1.5 * w, sub["D (T11)"], width=w, color="C3", label="Distilled BERT (D)")
            ax.set_xticks(rx, sub.index, rotation=32, ha="right", fontsize=8.5)
            ax.set_ylabel("Test macro-F1 (64 labels)")
            ax.set_title("Fair residual (R0) vs leaky residual (R) vs distillation (D)")
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8, loc="upper left", ncol=2)
        fig.tight_layout()
        p = fig_dir / "p4_b77_and_r0.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print("->", p)

    # Figure 3: Vietnamese robustness (left) & VI SMS <url> ablation PR-AUC (right)
    if df_rob is not None or df_url is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
        if df_rob is not None and "nodiac" in df_rob.columns:
            ax = axes[0]
            models = [m for m in ("written@0", "written@64", "tfidf_lr_c1@64", "E@64", "D@0", "D@64")
                      if m in set(df_rob["model"])]
            agg = df_rob[df_rob["model"].isin(models)].groupby("model")[["orig", "nodiac", "teencode"]].mean().reindex(models)
            mx = np.arange(len(models))
            w = 0.25
            ax.bar(mx - w, agg["orig"], width=w, color="C0", label="Original VI test")
            ax.bar(mx, agg["nodiac"], width=w, color="C1", label="Diacritics stripped")
            ax.bar(mx + w, agg["teencode"], width=w, color="C3", label="Teencode + 50% strip")
            ax.set_xticks(mx, models, rotation=22, ha="right", fontsize=8.5)
            ax.set_ylabel("Mean macro-F1 (5 VI datasets)")
            ax.set_title("Vietnamese test-time robustness (BoW vs PhoBERT)")
            ax.set_ylim(0, 0.85)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8.5)
        if df_url is not None:
            ax = axes[1]
            sub = df_url[df_url["split"] == "official"]
            ux = np.arange(len(sub))
            ax.plot(ux, sub["base PR-AUC"], "C7--o", lw=1.8, label="Written (base)")
            ax.plot(ux, sub["no_url PR-AUC"], "C2-s", lw=2.0, label="Written (zero <url>)")
            ax.plot(ux, sub["no_wrong6 PR-AUC"], "C3-^", lw=2.0, label="Written (zero top-6 wrong)")
            ax.set_xticks(ux, sub["budget"])
            ax.set_xlabel("Labelled examples")
            ax.set_ylabel("Test PR-AUC")
            ax.set_title("VI SMS (official): causal ablation of wrong link priors")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8.5, loc="lower right")
        fig.tight_layout()
        p = fig_dir / "p4_vi_robust_and_url.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print("->", p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p4-dir", type=Path, default=data.ROOT / "results", help="Directory containing p4_*.csv")
    ap.add_argument("--out-dir", type=Path, default=data.ROOT, help="Output root for reports/part4.md and figures/")
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args()

    verdicts = []
    sections = []

    v_t5c, md_t5c = sec_t5c(a.p4_dir)
    if v_t5c:
        verdicts.append(("T5c", "Written beats default-regularised TF-IDF+LR (`C = 1.0`) on E5", v_t5c))
        sections.append(md_t5c)

    v_mlm, md_mlm, df_mlm = sec_t12b(a.p4_dir)
    if v_mlm:
        verdicts.append(("T12b", "Distilled BERT (`D`) beats 250-step MLM domain adaptation (`M`) at 16 & 64", v_mlm))
        sections.append(md_mlm)

    v_r0, md_r0, df_r0 = sec_r0(a.p4_dir)
    if v_r0:
        verdicts.append(("T10b-R0a", "Fair residual (`R0` on `W@0`) beats leaky `R` at 64 labels", v_r0[0]))
        verdicts.append(("T10b-R0b", "Fair residual (`R0`) beats both `W` and `E` at 16 & 64 labels", v_r0[1]))
        sections.append(md_r0)

    v_11e, md_11e = sec_t11_ext(a.p4_dir)
    if v_11e:
        verdicts.append(("T11b-12", "With `n = 12` seeds, distilled BERT beats both `W` and `E` (Student-t CI)", v_11e))
        sections.append(md_11e)

    v_b77, md_b77, df_b77 = sec_b77(a.p4_dir)
    if v_b77:
        verdicts.append(("T11-B77a", "Banking77 fixed distillation (`D_b77@0`) beats `W@0`", v_b77[0]))
        verdicts.append(("T11-B77b", "Banking77 KL-replay (`D_b77_kl`) beats `W` at 16 & 64 and beats plain FT at 16", v_b77[1]))
        sections.append(md_b77)

    v_t14, md_t14 = sec_t14(a.p4_dir)
    if v_t14:
        verdicts.append(("T14", "ViHSD gains (`written > random`, `D@64 > E@64`) survive removing 12% leakage & conflicts", v_t14))
        sections.append(md_t14)

    v_url, md_t16, df_url = sec_t16(a.p4_dir)
    if v_url:
        verdicts.append(("T16-url", "Zeroing `<url>` in written `W1` improves VI SMS official PR-AUC at 8 & 64", v_url))
        sections.append(md_t16)

    md_t15, df_rob = sec_t15(a.p4_dir)
    if md_t15:
        sections.append(md_t15)

    md_t13 = sec_t13_diag(a.p4_dir)
    if md_t13:
        sections.append(md_t13)

    v_table = pd.DataFrame(
        [{"test": t, "claim": c, "verdict": f"**{v}**"} for t, c, v in verdicts]
    ).to_markdown(index=False) if verdicts else "_No confirmatory CSVs present yet._"

    report = "\n".join([
        "# Part 4: follow-up confirmatory tests and review-driven diagnostics",
        "",
        "Rules registered in `docs/PREREG.md` (Part 4, 2026-11-22) before any Part 4 experiment ran. "
        "All confirmatory verdicts use exact paired Student-t 95% CIs (`*` = 95% t-CI excludes 0); Holm-Bonferroni counts are reported alongside.",
        "",
        v_table,
        "",
        *sections,
    ])
    out = a.out_dir / "reports" / "part4.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"-> {out}")
    for t, _, v in verdicts:
        print(f"  {t:10s} **{v}**")

    if not a.no_figs:
        make_figures(a.out_dir, df_mlm, df_b77, df_r0, df_rob, df_url)


if __name__ == "__main__":
    main()
