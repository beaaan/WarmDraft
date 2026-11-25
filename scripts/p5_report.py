"""Score all Phase 5 pre-registered hypotheses (T17-T20) with exact paired Student-t 95% CIs
and Holm-Bonferroni corrections, writing reports/part5.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from p4_perturb import holm_bonferroni, paired_t_ci
from warmdraft import data

RES = data.ROOT / "results"
OUT = data.ROOT / "reports" / "part5.md"
DS9 = list(data.EVAL_DATASETS)
COMP5 = ["vi_sms", "vi_ocd", "sst2", "vsmec", "vihsd"]
VI5 = ["vi_sms", "vi_ocd", "vsfc_topic", "vsmec", "vihsd"]


def fmt(diff) -> tuple[float, float, float, float, str]:
    m, lo, hi, p = paired_t_ci(diff)
    if np.isnan(m):
        return m, lo, hi, p, "—"
    star = "*" if (lo > 0 or hi < 0) else ""
    return m, lo, hi, p, f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


def _load_main() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(RES / "main.csv"), pd.read_csv(RES / "main_ext.csv")], ignore_index=True)
    df["budget"] = df["budget"].astype(str)
    return df


def section_t17() -> tuple[dict[str, str], list[str]]:
    verdicts = {}
    lines = ["## T17. Third Frontier Writer Family (`gemini-4-neon`) & Cross-Family Ensembling", ""]
    p_neon = RES / "p5_neon_main.csv"
    if not p_neon.exists():
        return verdicts, lines + ["_Not yet run._", ""]

    main = _load_main()
    neon = pd.read_csv(p_neon)
    neon["budget"] = neon["budget"].astype(str)

    # Family comparison table at b=0, 8, 64, 256 (official splits)
    orig_w = main[(main.scheme == "official") & (main.arm == "written")].copy()
    orig_w["family"] = orig_w["write"].str.split("_").str[0]
    rnd = main[(main.scheme == "official") & (main.arm == "random")]

    rows_fam = []
    n_beat_rnd8, n_beat_shuf0, n_beat_shuf8 = 0, 0, 0
    p_rnd8, p_shuf0, p_shuf8 = [], [], []

    for ds in DS9:
        op0 = orig_w[(orig_w.dataset == ds) & (orig_w.family == "opus") & (orig_w.budget == "0")].macro_f1.mean()
        as0 = orig_w[(orig_w.dataset == ds) & (orig_w.family == "astra") & (orig_w.budget == "0")].macro_f1.mean()
        ne0 = neon[(neon.dataset == ds) & (neon.scheme == "official") & (neon.arm == "written") & (neon.budget == "0")].macro_f1.mean()

        # Paired by seed (0..9)
        ne8_s = neon[(neon.dataset == ds) & (neon.scheme == "official") & (neon.arm == "written") & (neon.budget == "8")].groupby("seed").macro_f1.mean()
        r8_s = rnd[(rnd.dataset == ds) & (rnd.budget == "8")].groupby("seed").macro_f1.mean()
        sh0_s = neon[(neon.dataset == ds) & (neon.scheme == "official") & (neon.arm == "shuffled") & (neon.budget == "0")].groupby("seed").macro_f1.mean()
        ne0_s = neon[(neon.dataset == ds) & (neon.scheme == "official") & (neon.arm == "written") & (neon.budget == "0")].groupby("seed").macro_f1.mean()
        sh8_s = neon[(neon.dataset == ds) & (neon.scheme == "official") & (neon.arm == "shuffled") & (neon.budget == "8")].groupby("seed").macro_f1.mean()

        m_r8, lo_r8, _, pr8, txt_r8 = fmt((ne8_s - r8_s).to_numpy())
        m_s0, lo_s0, _, ps0, txt_s0 = fmt((ne0_s - sh0_s).to_numpy())
        m_s8, lo_s8, _, ps8, txt_s8 = fmt((ne8_s - sh8_s).to_numpy())

        n_beat_rnd8 += int(lo_r8 > 0)
        n_beat_shuf0 += int(lo_s0 > 0)
        n_beat_shuf8 += int(lo_s8 > 0)
        p_rnd8.append(pr8 if m_r8 > 0 else 1.0)
        p_shuf0.append(ps0 if m_s0 > 0 else 1.0)
        p_shuf8.append(ps8 if m_s8 > 0 else 1.0)

        ne64 = neon[(neon.dataset == ds) & (neon.scheme == "official") & (neon.arm == "written") & (neon.budget == "64")].macro_f1.mean()
        op64 = orig_w[(orig_w.dataset == ds) & (orig_w.family == "opus") & (orig_w.budget == "64")].macro_f1.mean()
        as64 = orig_w[(orig_w.dataset == ds) & (orig_w.family == "astra") & (orig_w.budget == "64")].macro_f1.mean()

        rows_fam.append({
            "dataset": ds,
            "Opus@0": f"{op0:.3f}", "Astra@0": f"{as0:.3f}", "Neon@0": f"{ne0:.3f}",
            "Opus@64": f"{op64:.3f}", "Astra@64": f"{as64:.3f}", "Neon@64": f"{ne64:.3f}",
            "Neon − Random @8 [t-CI]": txt_r8,
            "Neon − Shuf @8 [t-CI]": txt_s8,
        })

    # Add mean row
    df_f = pd.DataFrame(rows_fam)
    mean_op0 = float(np.mean([float(x) for x in df_f["Opus@0"]]))
    mean_as0 = float(np.mean([float(x) for x in df_f["Astra@0"]]))
    mean_ne0 = float(np.mean([float(x) for x in df_f["Neon@0"]]))
    mean_op64 = float(np.mean([float(x) for x in df_f["Opus@64"]]))
    mean_as64 = float(np.mean([float(x) for x in df_f["Astra@64"]]))
    mean_ne64 = float(np.mean([float(x) for x in df_f["Neon@64"]]))
    holm_r8 = sum(p < 0.05 for p in holm_bonferroni(p_rnd8))
    holm_s0 = sum(p < 0.05 for p in holm_bonferroni(p_shuf0))
    holm_s8 = sum(p < 0.05 for p in holm_bonferroni(p_shuf8))

    ok_17a = (n_beat_rnd8 == 9) and (n_beat_shuf0 == 9) and (n_beat_shuf8 == 9)
    verdicts["T17a"] = "**PASS**" if ok_17a else "**FAIL**"
    lines += [
        "### T17a. Cross-Family Generalization (Claude Opus 5.5 vs GPT-6.2-Astra vs Gemini 4 Neon)", "",
        df_f.to_markdown(index=False), "",
        f"- **9-dataset mean W@0:** Opus `{mean_op0:.3f}` | Astra `{mean_as0:.3f}` | **Gemini 4 Neon `{mean_ne0:.3f}`**",
        f"- **9-dataset mean W@64:** Opus `{mean_op64:.3f}` | Astra `{mean_as64:.3f}` | **Gemini 4 Neon `{mean_ne64:.3f}`**",
        f"- **T17a verdict:** {verdicts['T17a']} (`Neon > Random @8`: {n_beat_rnd8}/9 [Holm {holm_r8}/9]; `Neon > Shuffled @0`: {n_beat_shuf0}/9 [Holm {holm_s0}/9]; `@8`: {n_beat_shuf8}/9 [Holm {holm_s8}/9]).",
        "",
    ]

    # T17b: Cross-family ensemble
    p_ens = RES / "p5_ensemble.csv"
    if p_ens.exists():
        ens = pd.read_csv(p_ens)
        ens["budget"] = ens["budget"].astype(str)
        rows_e = []
        n_c3_gt_s1 = 0
        c3_means, s3_means, s1_means, e9_means = [], [], [], []
        for ds in DS9:
            sub0 = ens[(ens.dataset == ds) & (ens.budget == "0")]
            s1 = sub0[sub0.group == "single"].groupby("seed").macro_f1.mean()
            s3 = sub0[sub0.group == "same3"].groupby("seed").macro_f1.mean()
            c3 = sub0[sub0.group == "cross3"].groupby("seed").macro_f1.mean()
            e9 = sub0[sub0.group == "ens9"].groupby("seed").macro_f1.mean()

            # Also budget 64
            sub64 = ens[(ens.dataset == ds) & (ens.budget == "64")]
            s1_64 = sub64[sub64.group == "single"].groupby("seed").macro_f1.mean().mean()
            s3_64 = sub64[sub64.group == "same3"].groupby("seed").macro_f1.mean().mean()
            c3_64 = sub64[sub64.group == "cross3"].groupby("seed").macro_f1.mean().mean()
            e9_64 = sub64[sub64.group == "ens9"].groupby("seed").macro_f1.mean().mean()

            s1m, s3m, c3m, e9m = s1.mean(), s3.mean(), c3.mean(), e9.mean()
            s1_means.append(s1m); s3_means.append(s3m); c3_means.append(c3m); e9_means.append(e9m)
            n_c3_gt_s1 += int(c3m > s1m)
            rows_e.append({
                "dataset": ds,
                "single@0": f"{s1m:.3f}", "same3@0": f"{s3m:.3f}", "cross3@0": f"{c3m:.3f}", "ens9@0": f"{e9m:.3f}",
                "cross3 − single @0": f"{c3m - s1m:+.3f}",
                "cross3 − same3 @0": f"{c3m - s3m:+.3f}",
                "single/same3/cross3/ens9 @64": f"{s1_64:.3f}/{s3_64:.3f}/{c3_64:.3f}/{e9_64:.3f}",
            })
        _, _, _, _, txt_ds_c3_s3 = fmt(np.array(c3_means) - np.array(s3_means))
        _, _, _, _, txt_ds_c3_s1 = fmt(np.array(c3_means) - np.array(s1_means))
        s3_sub = ens[(ens.budget == "0") & (ens.group == "same3")].pivot_table(
            index="dataset", columns="sub", values="macro_f1", aggfunc="mean"
        )
        m_op3 = float(s3_sub["same3_opus"].mean())
        m_as3 = float(s3_sub["same3_astra"].mean())
        m_ne3 = float(s3_sub["same3_neon"].mean())
        n_ne3_gt_c3 = int((s3_sub["same3_neon"].loc[DS9].to_numpy() > np.array(c3_means)).sum())
        ok_17b = (n_c3_gt_s1 >= 7) and (float(np.mean(c3_means)) > float(np.mean(s3_means)))
        verdicts["T17b"] = "**PASS**" if ok_17b else "**FAIL**"
        lines += [
            "### T17b. Cross-Family (`1+1+1`) vs Same-Family (`3×`) Ensembling (Matched 3-Draft Budget)", "",
            pd.DataFrame(rows_e).to_markdown(index=False), "",
            f"- **9-dataset mean @0:** `single = {np.mean(s1_means):.3f}`, `same3 = {np.mean(s3_means):.3f}` (`3×Opus = {m_op3:.3f}`, `3×Astra = {m_as3:.3f}`, **`3×Neon = {m_ne3:.3f}`**), `cross3 = {np.mean(c3_means):.3f}`, `ens9 = {np.mean(e9_means):.3f}`",
            f"- **Averaging-artefact caveat:** `3×Neon` (`{m_ne3:.3f}`) beats `cross3` (`{np.mean(c3_means):.3f}`) on **{n_ne3_gt_c3}/9** datasets at matched 3-draft cost and also exceeds `ens9` (`{np.mean(e9_means):.3f}`).",
            f"- **Dataset-level paired t-CI (`df = 8`):** `cross3 − single = {txt_ds_c3_s1}`; `cross3 − same3 = {txt_ds_c3_s3}`",
            f"- **T17b verdict:** {verdicts['T17b']} (`cross3 > single` on {n_c3_gt_s1}/9; mean `cross3` {np.mean(c3_means):.4f} vs `same3` {np.mean(s3_means):.4f}; descriptive caveat above).",
            "",
        ]
    return verdicts, lines


def section_t18() -> tuple[dict[str, str], list[str]]:
    verdicts = {}
    lines = ["## T18. Compositional ReLU Weight-Space Programming (`WarmDraft-Comp` vs T6)", ""]
    p_t6 = RES / "p5_comp_t6.csv"
    p_m = RES / "p5_comp.csv"
    if not p_t6.exists():
        return verdicts, lines + ["_Not yet run._", ""]

    t6 = pd.read_csv(p_t6)
    rows = []
    comp_deltas, std_deltas = [], []
    n_comp_gt_std = 0
    for ds in COMP5:
        sub = t6[t6.dataset == ds]
        op = sub[sub.group == "opus"].delta_t6.mean()
        as_ = sub[sub.group == "astra"].delta_t6.mean()
        ns = sub[sub.group == "neon_std"].delta_t6.mean()
        nc = sub[sub.group == "neon_comp"].delta_t6.mean()
        net_ns = sub[sub.group == "neon_std"].f1_network.mean()
        net_nc = sub[sub.group == "neon_comp"].f1_network.mean()
        nb_ns = sub[sub.group == "neon_std"].n_neg_bias.mean()
        nb_nc = sub[sub.group == "neon_comp"].n_neg_bias.mean()
        nw_ns = sub[sub.group == "neon_std"].n_neg_weights.mean()
        nw_nc = sub[sub.group == "neon_comp"].n_neg_weights.mean()
        comp_deltas.append(nc); std_deltas.append(ns)
        n_comp_gt_std += int(nc > ns)
        rows.append({
            "dataset": ds,
            "Opus (f−K)": f"{op:+.4f}", "Astra (f−K)": f"{as_:+.4f}",
            "Neon Std (f−K)": f"{ns:+.4f}", "Neon Comp (f−K)": f"{nc:+.4f}",
            "neg-bias units (Std→Comp)": f"{nb_ns:.1f}→{nb_nc:.1f}",
            "neg W1 weights (Std→Comp)": f"{nw_ns:.0f}→{nw_nc:.0f}",
            "W@0 F1 (Std→Comp)": f"{net_ns:.3f}→{net_nc:.3f}",
        })
    mean_comp_t6 = float(np.mean(comp_deltas))
    mean_std_t6 = float(np.mean(std_deltas))
    ok_18a = (mean_comp_t6 >= 0.015) and (n_comp_gt_std >= 4)
    verdicts["T18a"] = "**PASS**" if ok_18a else "**FAIL**"
    lines += [
        "### T18a. Non-Linearity Gap `f(x) − K(x)` (Exact T6 Formula, 20 Noise Seeds)", "",
        pd.DataFrame(rows).to_markdown(index=False), "",
        f"- **5-dataset mean `f − K`:** Neon Std `{mean_std_t6:+.4f}` → **Neon Comp `{mean_comp_t6:+.4f}`** (T6 threshold `>= +0.015`).",
        f"- **T18a verdict:** {verdicts['T18a']} (mean `f − K` = `{mean_comp_t6:+.4f}`, `Comp > Std` on {n_comp_gt_std}/5).",
        "",
    ]

    if p_m.exists():
        cm = pd.read_csv(p_m)
        cm["budget"] = cm["budget"].astype(str)
        rows_b = []
        for (ds, sch), g in cm.groupby(["dataset", "scheme"], sort=False):
            for b in ("0", "8", "64", "256", "all"):
                s_std = g[(g.group == "neon_std") & (g.budget == b)].groupby("seed").macro_f1.mean()
                s_cmp = g[(g.group == "neon_comp") & (g.budget == b)].groupby("seed").macro_f1.mean()
                _, _, _, _, txt_f1 = fmt((s_cmp - s_std).to_numpy())
                pr_std = g[(g.group == "neon_std") & (g.budget == b)].groupby("seed").pr_auc.mean()
                pr_cmp = g[(g.group == "neon_comp") & (g.budget == b)].groupby("seed").pr_auc.mean()
                _, _, _, _, txt_pr = fmt((pr_cmp - pr_std).to_numpy())
                rows_b.append({
                    "panel": f"{ds}/{sch}", "budget": b,
                    "Std F1": f"{s_std.mean():.3f}", "Comp F1": f"{s_cmp.mean():.3f}",
                    "Comp − Std F1 [t-CI]": txt_f1,
                    "Comp − Std PR-AUC [t-CI]": txt_pr,
                })
        lines += ["### T18b. Descriptive Accuracy & VI SMS PR-AUC (`Neon Comp` vs `Neon Std`)", "", pd.DataFrame(rows_b).to_markdown(index=False), ""]
    return verdicts, lines


def section_t19() -> tuple[dict[str, str], list[str]]:
    verdicts = {}
    lines = ["## T19 / T19-R. Distillation Hillclimbing: Universal-Anchor Diagnostic & Regime-Matched 3-Family / Neon Teachers", ""]
    d1 = pd.read_csv(RES / "distill.csv"); d1["budget"] = d1["budget"].astype(str)
    h1 = pd.read_csv(RES / "hybrid.csv"); h1["budget"] = h1["budget"].astype(str)
    mlm = pd.read_csv(RES / "p4_mlm.csv"); mlm["budget"] = mlm["budget"].astype(str)
    b77_fix = pd.read_csv(RES / "p4_b77_fix.csv"); b77_fix["budget"] = b77_fix["budget"].astype(str)

    # 1. Negative diagnostic from initial T19 universal-anchor run (p5_distill_v2.csv)
    p_v2 = RES / "p5_distill_v2.csv"
    if p_v2.exists():
        v2 = pd.read_csv(p_v2); v2["budget"] = v2["budget"].astype(str)
        diag_rows = []
        for ds in sorted(v2[v2.arm == "D_v2_single"].dataset.unique()):
            for b in ("0", "16", "64", "256"):
                s_v2 = v2[(v2.dataset == ds) & (v2.arm == "D_v2_single") & (v2.budget == b)].set_index("seed").macro_f1
                s_d1 = d1[(d1.dataset == ds) & (d1.arm == "D") & (d1.budget == b)].set_index("seed").macro_f1
                cs = sorted(set(s_v2.index) & set(s_d1.index))
                if not cs: continue
                diag_rows.append({
                    "dataset": ds, "b": b, "n": len(cs),
                    "D_T11": f"{s_d1.loc[cs].mean():.3f}",
                    "D_v2_single (univ anchor)": f"{s_v2.loc[cs].mean():.3f}",
                    "v2 − T11 [t-CI]": fmt((s_v2.loc[cs] - s_d1.loc[cs]).to_numpy())[4],
                })
        if diag_rows:
            lines += [
                "### Diagnostic Finding (T19 Universal-Anchor Negative Result)", "",
                "Applying Banking77's aggressive Stage-1 schedule (`500` steps, `head_lr=1e-3`, `T=2.0`) plus universal Stage-2 self-KL replay (`λ·T²`) to binary tasks (`b >= C`) degraded both `vi_sms` and `vi_ocd` vs T11 (overfitting noisy teachers in Stage 1 and freezing adaptation in Stage 2):", "",
                pd.DataFrame(diag_rows).to_markdown(index=False), "",
            ]

    # 2. Pre-registered T19-R (regime-matched 3-family & Gemini-4-Neon teachers)
    p_3f = RES / "p5_distill_3fam.csv"
    if not p_3f.exists():
        return verdicts, lines + ["_T19-R not yet run._", ""]

    df3 = pd.read_csv(p_3f); df3["budget"] = df3["budget"].astype(str)
    have_ens3 = "D_ens3" in set(df3["arm"])
    have_neon = "D_neon" in set(df3["arm"])

    rows = []
    cnt_ra_0, cnt_ra_16 = 0, 0
    cnt_rb_16, cnt_rb_64 = 0, 0
    cnt_rb_ens_16, cnt_rb_ens_64 = 0, 0
    cnt_neon_both_16, cnt_neon_both_64 = 0, 0
    cnt_vs_mlm_16, cnt_vs_mlm_64 = 0, 0
    pra_0, pra_16 = [], []
    prb_16_w, prb_16_e, prb_64_w, prb_64_e = [], [], [], []

    for ds in DS9:
        for b in ("0", "16", "64", "256"):
            d11 = d1[(d1.dataset == ds) & (d1.arm == "D") & (d1.budget == b)].set_index("seed").macro_f1
            # For Banking77 also note Part-4 fixed reference
            w_s = (d1[(d1.dataset == ds) & (d1.arm == "W") & (d1.budget == "0")] if b == "0"
                   else h1[(h1.dataset == ds) & (h1.arm == "W") & (h1.budget == b)]).set_index("seed").macro_f1
            e_s = None if b == "0" else h1[(h1.dataset == ds) & (h1.arm == "E") & (h1.budget == b)].set_index("seed").macro_f1
            m_s = None if b == "0" else mlm[(mlm.dataset == ds) & (mlm.arm == "M") & (mlm.budget == b)].set_index("seed").macro_f1

            s_ens3 = df3[(df3.dataset == ds) & (df3.arm == "D_ens3") & (df3.budget == b)].set_index("seed").macro_f1 if have_ens3 else pd.Series(dtype=float)
            s_neon = df3[(df3.dataset == ds) & (df3.arm == "D_neon") & (df3.budget == b)].set_index("seed").macro_f1 if have_neon else pd.Series(dtype=float)
            w_ens3 = df3[(df3.dataset == ds) & (df3.arm == "W_ens3") & (df3.budget == "0")].set_index("seed").macro_f1 if have_ens3 else pd.Series(dtype=float)

            ce = sorted(set(d11.index) & set(s_ens3.index))
            cn = sorted(set(d11.index) & set(s_neon.index))

            m_ed, lo_ed, _, ped, txt_ed = fmt((s_ens3.loc[ce] - d11.loc[ce]).to_numpy()) if ce else (np.nan, np.nan, np.nan, np.nan, "—")
            txt_nd = fmt((s_neon.loc[cn] - d11.loc[cn]).to_numpy())[4] if cn else "—"

            txt_ew = txt_ee = "—"
            if ce and b != "0":
                mw, low, _, pw, txt_ew = fmt((s_ens3.loc[ce] - w_s.loc[ce]).to_numpy())
                me, loe, _, pe, txt_ee = fmt((s_ens3.loc[ce] - e_s.loc[ce]).to_numpy())
                _, lom, _, _, _ = fmt((s_ens3.loc[ce] - m_s.loc[ce]).to_numpy())
                if b == "16":
                    cnt_ra_16 += int(lo_ed > 0)
                    pra_16.append(ped if m_ed > 0 else 1.0)
                    cnt_rb_16 += int(low > 0 and loe > 0)
                    prb_16_w.append(pw if mw > 0 else 1.0)
                    prb_16_e.append(pe if me > 0 else 1.0)
                    cnt_vs_mlm_16 += int(lom > 0)
                    if len(w_ens3):
                        _, low3, _, _, _ = fmt((s_ens3.loc[ce] - w_ens3.loc[ce]).to_numpy())
                        cnt_rb_ens_16 += int(low3 > 0 and loe > 0)
                elif b == "64":
                    cnt_rb_64 += int(low > 0 and loe > 0)
                    prb_64_w.append(pw if mw > 0 else 1.0)
                    prb_64_e.append(pe if me > 0 else 1.0)
                    cnt_vs_mlm_64 += int(lom > 0)
                    if len(w_ens3):
                        _, low3, _, _, _ = fmt((s_ens3.loc[ce] - w_ens3.loc[ce]).to_numpy())
                        cnt_rb_ens_64 += int(low3 > 0 and loe > 0)
            elif ce and b == "0":
                cnt_ra_0 += int(lo_ed > 0)
                pra_0.append(ped if m_ed > 0 else 1.0)
                txt_ew = fmt((s_ens3.loc[ce] - w_s.loc[ce]).to_numpy())[4]

            if cn and b in ("16", "64"):
                _, lnw, _, _, _ = fmt((s_neon.loc[cn] - w_s.loc[cn]).to_numpy())
                _, lne, _, _, _ = fmt((s_neon.loc[cn] - e_s.loc[cn]).to_numpy())
                if b == "16":
                    cnt_neon_both_16 += int(lnw > 0 and lne > 0)
                else:
                    cnt_neon_both_64 += int(lnw > 0 and lne > 0)

            rows.append({
                "dataset": ds, "b": b,
                "W": f"{w_s.mean():.3f}",
                "E": "—" if e_s is None else f"{e_s.mean():.3f}",
                "M": "—" if m_s is None else f"{m_s.mean():.3f}",
                "D_T11": f"{d11.mean():.3f}",
                "D_neon": f"{s_neon.mean():.3f}" if len(s_neon) else "—",
                "D_ens3": f"{s_ens3.mean():.3f}" if len(s_ens3) else "—",
                "ens3−T11": txt_ed,
                "neon−T11": txt_nd,
                "ens3−W": txt_ew,
                "ens3−E": txt_ee,
            })

    lines += ["### T19-R. Regime-Matched Distillation with 3-Family Consensus & Gemini-4-Neon Teachers", "", pd.DataFrame(rows).to_markdown(index=False), ""]
    if have_ens3 and len(pra_0) == 9:
        h_ra_0 = sum(p < 0.05 for p in holm_bonferroni(pra_0))
        h_ra_16 = sum(p < 0.05 for p in holm_bonferroni(pra_16))
        hb16_w, hb16_e = holm_bonferroni(prb_16_w), holm_bonferroni(prb_16_e)
        hb64_w, hb64_e = holm_bonferroni(prb_64_w), holm_bonferroni(prb_64_e)
        h_rb_16 = sum((pw < 0.05 and pe < 0.05) for pw, pe in zip(hb16_w, hb16_e))
        h_rb_64 = sum((pw < 0.05 and pe < 0.05) for pw, pe in zip(hb64_w, hb64_e))
        ok_ra = (cnt_ra_0 >= 6) and (cnt_ra_16 >= 5)
        ok_rb = (cnt_rb_16 >= 7) and (cnt_rb_64 >= 7)
        verdicts["T19-Ra"] = "**PASS**" if ok_ra else "**FAIL**"
        verdicts["T19-Rb"] = "**PASS**" if ok_rb else "**FAIL**"
        lines += [
            f"- **T19-Ra (`D_ens3 > D_T11`):** {verdicts['T19-Ra']} (`b=0`: {cnt_ra_0}/9 [Holm {h_ra_0}/9]; `b=16`: {cnt_ra_16}/9 [Holm {h_ra_16}/9]).",
            f"- **T19-Rb (`D_ens3 > both W & E`, exact `df=5` Student-t CI):** {verdicts['T19-Rb']} (`b=16`: {cnt_rb_16}/9 [Holm {h_rb_16}/9]; `b=64`: {cnt_rb_64}/9 [Holm {h_rb_64}/9]; vs `W_ens3@0 & E`: {cnt_rb_ens_16}/9 @16, {cnt_rb_ens_64}/9 @64; vs `M` 250-step MLM: {cnt_vs_mlm_16}/9 @16, {cnt_vs_mlm_64}/9 @64).",
        ]
        if have_neon:
            lines.append(f"- **Single-writer scaling (`D_neon > both W & E`):** `b=16`: {cnt_neon_both_16}/9; `b=64`: {cnt_neon_both_64}/9.")
    lines.append("")
    return verdicts, lines


def section_t20() -> tuple[dict[str, str], list[str]]:
    verdicts = {}
    lines = ["## T20. Vietnamese Diacritic Resilience: Bigram Cloning (CPU) & `DiacUDA` (GPU)", ""]

    p_cpu = RES / "p5_vi_diac_cpu.csv"
    if p_cpu.exists():
        c = pd.read_csv(p_cpu)
        c["budget"] = c["budget"].astype(str)
        rows = []
        n_nodiac_win, n_orig_safe = 0, 0
        for ds in VI5:
            for b in ("0", "64"):
                sub = c[(c.dataset == ds) & (c.budget == b)]
                if b == "0":
                    # True write-level unit (df = 8 across 9 writes; zero labels has no label-draw variance)
                    def _w(mode, reg):
                        return sub[(sub["mode"] == mode) & (sub["regime"] == reg)].groupby("write").macro_f1.mean()
                    b_orig, bg_orig, al_orig = _w("base", "orig"), _w("clone_bigram", "orig"), _w("clone_all", "orig")
                    b_tc, bg_tc, al_tc = _w("base", "teencode"), _w("clone_bigram", "teencode"), _w("clone_all", "teencode")
                    b_nd, bg_nd, al_nd = _w("base", "nodiac"), _w("clone_bigram", "nodiac"), _w("clone_all", "nodiac")
                else:
                    def _s(mode, reg):
                        return sub[(sub["mode"] == mode) & (sub["regime"] == reg)].groupby("seed").macro_f1.mean()
                    b_orig, bg_orig, al_orig = _s("base", "orig"), _s("clone_bigram", "orig"), _s("clone_all", "orig")
                    b_tc, bg_tc, al_tc = _s("base", "teencode"), _s("clone_bigram", "teencode"), _s("clone_all", "teencode")
                    b_nd, bg_nd, al_nd = _s("base", "nodiac"), _s("clone_bigram", "nodiac"), _s("clone_all", "nodiac")

                m_nd, lo_nd, _, _, txt_nd = fmt((bg_nd - b_nd).to_numpy())
                m_or, _, _, _, txt_or = fmt((bg_orig - b_orig).to_numpy())
                _, _, _, _, txt_al_nd = fmt((al_nd - b_nd).to_numpy())
                _, _, _, _, txt_al_or = fmt((al_orig - b_orig).to_numpy())
                if b == "0":
                    n_nodiac_win += int(lo_nd > 0)
                    n_orig_safe += int(m_or > -0.005)
                nc_bg = sub[sub["mode"] == "clone_bigram"].n_cloned.mean()
                ck_bg = sub[sub["mode"] == "clone_bigram"].n_colliding_keys.mean()
                nc_al = sub[sub["mode"] == "clone_all"].n_cloned.mean()
                ck_al = sub[sub["mode"] == "clone_all"].n_colliding_keys.mean()
                rows.append({
                    "dataset": ds, "b": b,
                    "orig (base/bg/all)": f"{b_orig.mean():.3f}/{bg_orig.mean():.3f}/{al_orig.mean():.3f}",
                    "teencode (base/bg/all)": f"{b_tc.mean():.3f}/{bg_tc.mean():.3f}/{al_tc.mean():.3f}",
                    "nodiac (base/bg/all)": f"{b_nd.mean():.3f}/{bg_nd.mean():.3f}/{al_nd.mean():.3f}",
                    "bg−base nodiac": txt_nd,
                    "all−base nodiac": txt_al_nd,
                    "cloned/coll (bg vs all)": f"{nc_bg:.0f}/{ck_bg:.1f} vs {nc_al:.0f}/{ck_al:.1f}",
                })
        ok_20a = (n_nodiac_win >= 4) and (n_orig_safe == 5)
        verdicts["T20a"] = "**PASS**" if ok_20a else "**FAIL**"
        lines += [
            "### T20a. Zero-Label CPU Bigram Diacritic Cloning & Unigram Homograph Ablation", "",
            pd.DataFrame(rows).to_markdown(index=False), "",
            f"- **T20a verdict:** {verdicts['T20a']} (`clone_bigram > base` on `nodiac` @0: {n_nodiac_win}/5; `orig` delta > −0.005: {n_orig_safe}/5).",
            "",
        ]

    p_gpu = RES / "p5_vi_diac_gpu.csv"
    if p_gpu.exists():
        g = pd.read_csv(p_gpu)
        g["budget"] = g["budget"].astype(str)
        rows_g = []
        win_nd0, win_nd64, win_tc0, safe_orig = 0, 0, 0, 0
        for ds in VI5:
            for b in ("0", "16", "64"):
                sub = g[(g.dataset == ds) & (g.budget == b)]
                def _sg(arm, reg):
                    return sub[(sub.arm == arm) & (sub.regime == reg)].set_index("seed").macro_f1
                e_or, u_or = _sg("D_ens3", "orig"), _sg("diacuda", "orig")
                e_tc, u_tc = _sg("D_ens3", "teencode"), _sg("diacuda", "teencode")
                e_nd, u_nd = _sg("D_ens3", "nodiac"), _sg("diacuda", "nodiac")
                cs = sorted(set(e_or.index) & set(u_or.index))
                if not cs:
                    continue
                mor, _, _, _, tor = fmt((u_or.loc[cs] - e_or.loc[cs]).to_numpy())
                mtc, lotc, _, _, ttc = fmt((u_tc.loc[cs] - e_tc.loc[cs]).to_numpy())
                mnd, lond, _, _, tnd = fmt((u_nd.loc[cs] - e_nd.loc[cs]).to_numpy())
                if b == "0":
                    win_nd0 += int(lond > 0)
                    win_tc0 += int(lotc > 0)
                    safe_orig += int(mor >= -0.015)
                elif b == "64":
                    win_nd64 += int(lond > 0)
                rows_g.append({
                    "dataset": ds, "b": b,
                    "orig (v2→UDA)": f"{e_or.loc[cs].mean():.3f}→{u_or.loc[cs].mean():.3f}",
                    "teencode (v2→UDA)": f"{e_tc.loc[cs].mean():.3f}→{u_tc.loc[cs].mean():.3f}",
                    "nodiac (v2→UDA)": f"{e_nd.loc[cs].mean():.3f}→{u_nd.loc[cs].mean():.3f}",
                    "UDA−v2 orig": tor, "UDA−v2 teencode": ttc, "UDA−v2 nodiac": tnd,
                })
        if rows_g:
            ok_20b = (win_nd0 >= 4) and (win_nd64 >= 4) and (win_tc0 >= 3) and (safe_orig == 5)
            verdicts["T20b"] = "**PASS**" if ok_20b else "**FAIL**"
            lines += [
                "### T20b. GPU Diacritic-Consistency Distillation (`DiacUDA` vs `D_v2_ens3`, Unseen Teencode)", "",
                pd.DataFrame(rows_g).to_markdown(index=False), "",
                f"- **T20b verdict:** {verdicts['T20b']} (`nodiac` @0: {win_nd0}/5, @64: {win_nd64}/5; unseen `teencode` @0: {win_tc0}/5; clean `orig` within −0.015: {safe_orig}/5).",
                "",
            ]
    return verdicts, lines


def section_t21_t22_t23() -> tuple[dict[str, str], list[str]]:
    verdicts = {}
    lines = ["## T21–T23. Cross-Model Audit Closure (Multilingual-E5 Rival, Leak-Free VI SMS Distillation, Single-Family `D_neon`)", ""]

    # --- T21: multilingual-e5-base ---
    p_e5 = RES / "p5_zeroshot_embed.csv"
    if p_e5.exists():
        e5 = pd.read_csv(p_e5); e5["budget"] = e5["budget"].astype(str)
        neon = pd.read_csv(RES / "p5_neon_main.csv"); neon["budget"] = neon["budget"].astype(str)
        main = _load_main()
        d3 = pd.read_csv(RES / "p5_distill_3fam.csv"); d3["budget"] = d3["budget"].astype(str)
        rows = []
        for ds in DS9:
            sub = e5[(e5.dataset == ds) & (e5.scheme == "official")]
            en_name = sub[sub.arm == "e5_name"].macro_f1.mean()
            en_desc = sub[sub.arm == "e5_desc"].macro_f1.mean()
            vi_desc_s = sub[sub.arm == "e5_desc_vi"].macro_f1
            vi_desc = vi_desc_s.mean() if len(vi_desc_s) else np.nan
            best_z = np.nanmax([en_name, en_desc, vi_desc])
            pr16 = sub[(sub.arm == "e5_lr_c10") & (sub.budget == "16")].macro_f1.mean()
            pr64 = sub[(sub.arm == "e5_lr_c10") & (sub.budget == "64")].macro_f1.mean()
            proto16 = sub[(sub.arm == "e5_proto") & (sub.budget == "16")].macro_f1.mean()
            w2f0 = main[(main.dataset == ds) & (main.scheme == "official") & (main.arm == "written") & (main.budget == "0")].macro_f1.mean()
            wne0 = neon[(neon.dataset == ds) & (neon.scheme == "official") & (neon.arm == "written") & (neon.budget == "0")].macro_f1.mean()
            de0 = d3[(d3.dataset == ds) & (d3.arm == "D_ens3") & (d3.budget == "0")].macro_f1.mean()
            de16 = d3[(d3.dataset == ds) & (d3.arm == "D_ens3") & (d3.budget == "16")].macro_f1.mean()
            de64 = d3[(d3.dataset == ds) & (d3.arm == "D_ens3") & (d3.budget == "64")].macro_f1.mean()
            rows.append({
                "dataset": ds,
                "E5_name@0": f"{en_name:.3f}",
                "E5_desc@0": f"{en_desc:.3f}",
                "E5_vi@0": "—" if np.isnan(vi_desc) else f"{vi_desc:.3f}",
                "Best_E5@0": f"{best_z:.3f}",
                "W_2f@0": f"{w2f0:.3f}",
                "W_neon@0": f"{wne0:.3f}",
                "D_ens3@0": f"{de0:.3f}",
                "E5_proto@16": f"{proto16:.3f}",
                "E5_lr@16/64": f"{pr16:.3f}/{pr64:.3f}",
                "D_ens3@16/64": f"{de16:.3f}/{de64:.3f}",
            })
        df_r = pd.DataFrame(rows)
        m_best = np.mean([float(x) for x in df_r["Best_E5@0"]])
        m_desc = np.mean([float(x) for x in df_r["E5_desc@0"]])
        m_w2f = np.mean([float(x) for x in df_r["W_2f@0"]])
        m_wne = np.mean([float(x) for x in df_r["W_neon@0"]])
        m_de0 = np.mean([float(x) for x in df_r["D_ens3@0"]])
        n_wne_gt_e5 = sum(float(a) > float(b) for a, b in zip(df_r["W_neon@0"], df_r["Best_E5@0"]))
        n_de0_gt_e5 = sum(float(a) > float(b) for a, b in zip(df_r["D_ens3@0"], df_r["Best_E5@0"]))
        lines += [
            "### T21. Zero-Export Local Multilingual Dense Encoder (`intfloat/multilingual-e5-base`, 278M) vs. WarmDraft-VN", "",
            df_r.to_markdown(index=False), "",
            f"- **9-dataset zero-label mean:** `E5_desc = {m_desc:.3f}` (`Best_E5 = {m_best:.3f}`) vs. CPU `W_2f@0 = {m_w2f:.3f}`, CPU `W_neon@0 = {m_wne:.3f}` (beats Best_E5 on {n_wne_gt_e5}/9), GPU `D_ens3@0 = {m_de0:.3f}` (beats Best_E5 on {n_de0_gt_e5}/9).",
            "",
        ]
        # Also report leak-free vi_sms splits for E5
        sub_lf = e5[(e5.dataset == "vi_sms") & (e5.scheme.isin(["dedup_grouped", "heldout_batch"]))]
        if len(sub_lf):
            lf_rows = []
            for sch in ["dedup_grouped", "heldout_batch"]:
                g = sub_lf[sub_lf.scheme == sch]
                lf_rows.append({
                    "split": sch,
                    "E5_name@0 (F1/PR)": f"{g[g.arm=='e5_name'].macro_f1.mean():.3f}/{g[g.arm=='e5_name'].pr_auc.mean():.3f}",
                    "E5_desc@0 (F1/PR)": f"{g[g.arm=='e5_desc'].macro_f1.mean():.3f}/{g[g.arm=='e5_desc'].pr_auc.mean():.3f}",
                    "E5_vi@0 (F1/PR)": f"{g[g.arm=='e5_desc_vi'].macro_f1.mean():.3f}/{g[g.arm=='e5_desc_vi'].pr_auc.mean():.3f}",
                    "E5_lr@16 (F1/PR)": f"{g[(g.arm=='e5_lr_c10')&(g.budget=='16')].macro_f1.mean():.3f}/{g[(g.arm=='e5_lr_c10')&(g.budget=='16')].pr_auc.mean():.3f}",
                    "E5_lr@64 (F1/PR)": f"{g[(g.arm=='e5_lr_c10')&(g.budget=='64')].macro_f1.mean():.3f}/{g[(g.arm=='e5_lr_c10')&(g.budget=='64')].pr_auc.mean():.3f}",
                })
            lines += ["**Leak-free VI SMS splits (`multilingual-e5-base`):**", "", pd.DataFrame(lf_rows).to_markdown(index=False), ""]

    # --- T22: Leak-free VI SMS distillation ---
    p_lf = RES / "p5_vi_sms_leakfree_distill.csv"
    if p_lf.exists():
        lf = pd.read_csv(p_lf); lf["budget"] = lf["budget"].astype(str)
        if {"E", "D_neon", "D_ens3"}.issubset(set(lf["arm"])):
            rows_lf = []
            for sch in ["dedup_grouped", "heldout_batch"]:
                g = lf[lf.scheme == sch]
                for b in ("0", "16", "64", "256"):
                    e_f1 = None if b == "0" else g[(g.arm == "E") & (g.budget == b)].set_index("seed").macro_f1
                    e_pr = None if b == "0" else g[(g.arm == "E") & (g.budget == b)].set_index("seed").pr_auc
                    dn_f1 = g[(g.arm == "D_neon") & (g.budget == b)].set_index("seed").macro_f1
                    dn_pr = g[(g.arm == "D_neon") & (g.budget == b)].set_index("seed").pr_auc
                    de_f1 = g[(g.arm == "D_ens3") & (g.budget == b)].set_index("seed").macro_f1
                    de_pr = g[(g.arm == "D_ens3") & (g.budget == b)].set_index("seed").pr_auc
                    wn0 = g[(g.arm == "W_neon") & (g.budget == "0")].macro_f1.mean()
                    we0 = g[(g.arm == "W_ens3") & (g.budget == "0")].macro_f1.mean()
                    d_ens_e_f1 = "—" if e_f1 is None else fmt((de_f1 - e_f1).to_numpy())[4]
                    d_ens_e_pr = "—" if e_pr is None else fmt((de_pr - e_pr).to_numpy())[4]
                    d_neo_e_f1 = "—" if e_f1 is None else fmt((dn_f1 - e_f1).to_numpy())[4]
                    rows_lf.append({
                        "split": sch, "b": b,
                        "W_n/W_3 @0": f"{wn0:.3f}/{we0:.3f}" if b == "0" else "—",
                        "E (F1/PR)": "—" if e_f1 is None else f"{e_f1.mean():.3f}/{e_pr.mean():.3f}",
                        "D_neon (F1/PR)": f"{dn_f1.mean():.3f}/{dn_pr.mean():.3f}",
                        "D_ens3 (F1/PR)": f"{de_f1.mean():.3f}/{de_pr.mean():.3f}",
                        "D_ens3−E F1 [df=5]": d_ens_e_f1,
                        "D_ens3−E PR [df=5]": d_ens_e_pr,
                        "D_neon−E F1 [df=5]": d_neo_e_f1,
                    })
            lines += [
                "### T22. Leak-Free VI SMS Distillation (`dedup_grouped` & `heldout_batch`, 6 Seeds)", "",
                pd.DataFrame(rows_lf).to_markdown(index=False), "",
            ]
        else:
            lines += [
                "### T22. Leak-Free VI SMS Distillation (`dedup_grouped` & `heldout_batch`)", "",
                f"_Queued for idle GPU / Colab (`{len(lf)}` partial `E` rows saved in `results/p5_vi_sms_leakfree_distill.csv`; script resumes cleanly)._", "",
            ]

    # --- T23: D_ens3 vs D_neon isolation ---
    p_3f = RES / "p5_distill_3fam.csv"
    if p_3f.exists():
        df3 = pd.read_csv(p_3f); df3["budget"] = df3["budget"].astype(str)
        if "D_neon" in set(df3["arm"]):
            rows_23 = []
            for b in ("0", "16", "64", "256"):
                n_wins, e_wins, diffs_ds = 0, 0, []
                for ds in DS9:
                    dn = df3[(df3.dataset == ds) & (df3.arm == "D_neon") & (df3.budget == b)].set_index("seed").macro_f1
                    de = df3[(df3.dataset == ds) & (df3.arm == "D_ens3") & (df3.budget == b)].set_index("seed").macro_f1
                    cs = sorted(set(dn.index) & set(de.index))
                    if not cs:
                        continue
                    diff = (de.loc[cs] - dn.loc[cs]).to_numpy()
                    m, lo, hi, p, txt = fmt(diff)
                    tr = np.array([(diff[k] + diff[k + 3]) / 2 for k in range(3)]) if len(cs) == 6 else diff
                    _, lo2, hi2, _, txt2 = fmt(tr)
                    diffs_ds.append(float(m))
                    e_wins += int(lo > 0)
                    n_wins += int(hi < 0)
                    rows_23.append({
                        "dataset": ds, "b": b,
                        "D_neon": f"{dn.loc[cs].mean():.3f}",
                        "D_ens3": f"{de.loc[cs].mean():.3f}",
                        "D_ens3 − D_neon [df=5]": txt,
                        "Triplet [df=2]": txt2,
                    })
            lines += [
                "### T23. Single-Family Frontier Teacher (`D_neon`) vs. 3-Family Consensus (`D_ens3`) Isolation", "",
                pd.DataFrame(rows_23).to_markdown(index=False), "",
            ]
            # Summary means per budget
            for b in ("0", "16", "64", "256"):
                mn = df3[(df3.arm == "D_neon") & (df3.budget == b)].groupby("dataset").macro_f1.mean().mean()
                me = df3[(df3.arm == "D_ens3") & (df3.budget == b)].groupby("dataset").macro_f1.mean().mean()
                lines.append(f"- **9-dataset mean @{b}:** `D_neon = {mn:.3f}` vs. `D_ens3 = {me:.3f}` (`D_ens3 − D_neon = {me - mn:+.3f}`)")
            lines.append("")

    return verdicts, lines


def main() -> None:
    all_v = {}
    body = [
        "# Part 5: Deepening & Hillclimbing Results (`T17–T23`)", "",
        "Pre-registered in `docs/PREREG.md` (Part 5, SHA-256 `d9255e26b7257575d156bf563aa2cb94aba0a25ee6f239bd186330b520dce4e0`; Follow-up Amendment `T21–T23` SHA-256 `E113C752B0814470998BF1A3C853487B3CF09C52FF995FBFE751A7CA86D4997B`) before runs. All confirmatory verdicts use exact paired Student-t 95% CIs (`*` = 95% t-CI excludes 0); Holm-Bonferroni counts reported alongside.", "",
    ]
    sections = [section_t17(), section_t18(), section_t19(), section_t20(), section_t21_t22_t23()]
    for v, _ in sections:
        all_v.update(v)
    if all_v:
        v_rows = [{"test": k, "verdict": val} for k, val in all_v.items()]
        body += [pd.DataFrame(v_rows).to_markdown(index=False), ""]
    for _, sec in sections:
        body += sec
    OUT.write_text("\n".join(body), encoding="utf-8")
    print(f"Wrote {OUT} ({len(body)} lines)")
    for k, val in all_v.items():
        print(f"  {k:6s}: {val}")


if __name__ == "__main__":
    main()
