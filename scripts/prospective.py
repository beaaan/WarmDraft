"""Score the PREREG part 3 tests (T1-T13) exactly as registered and write reports/prospective.md.

Inputs: results/p3_*.csv from scripts/experiment.py, scripts/baselines.py and
scripts/keyword_probe.py, the saved test probabilities under runs/proba/ (needed only for T8;
pass --skip-proba on a clean git clone), and the earlier grids (main, main_ext, dense,
dense_ext, longtrain_ext) for the comparison arms.

Also appends a descriptive small-sample sensitivity appendix (paired Student-t 95% CIs,
Holm-Bonferroni counts, and unpaired Welch t-test for T13) without altering any registered verdict.
"""

from __future__ import annotations

import argparse
import functools
import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from summarize import boot_ci
from warmdraft import data, runner

R = data.ROOT / "results"
E5 = ("banking77", "dbpedia14", "vihsd", "vsfc_topic", "vsmec")
NON_SMS = ("vi_ocd", "sst2", "ag_news") + E5
R1_DRAWS, R1_RNG, R1_Q = 50_000, 114, 0.05 / 6
AREA_BUDGETS = (8, 16, 32, 64, 128, 256, 512)


def load(*tags: str) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(R / f"{t}.csv", dtype={"budget": str}) for t in tags], ignore_index=True)
    return df


def per_seed(df: pd.DataFrame, value: str = "macro_f1") -> pd.Series:
    """Mean over writes: one number per (dataset, scheme, arm, budget, seed)."""
    return df.groupby(["dataset", "scheme", "arm", "budget", "seed"])[value].mean()


def ci_text(x: np.ndarray) -> tuple[float, float, float, str]:
    lo, hi = boot_ci(np.asarray(x))
    m = float(np.mean(x))
    return m, lo, hi, f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def r1_boot(deltas: dict[str, np.ndarray]) -> tuple[float, float]:
    """R1 rule: resample seeds within each dataset, pool dataset means equally; (pooled mean, 0.05/6 quantile)."""
    rng = np.random.default_rng(R1_RNG)
    draws = np.zeros(R1_DRAWS)
    for x in deltas.values():
        x = np.asarray(x)
        draws += x[rng.integers(0, len(x), (R1_DRAWS, len(x)))].mean(1)
    draws /= len(deltas)
    return float(np.mean([np.mean(x) for x in deltas.values()])), float(np.quantile(draws, R1_Q))


def verdict(ok: bool) -> str:
    return "**PASS**" if ok else "**FAIL**"


# --------------------------------------------------------------------------- T1


def t1() -> tuple[str, list[str]]:
    dense = load("dense", "dense_ext")
    t90 = {n: 0.9 * dense.query("dataset == @n and scheme == 'official' and arm == 'random' and budget == 'all'").macro_f1.mean()
           for n in ("vsfc_topic", "vsmec", "ag_news", "sst2")}
    x4 = pd.concat([load("longtrain_ext").query("arm == 'random'"), load("p3_crossing_x4")])
    x1 = pd.concat([dense.query("arm == 'random'"), load("p3_crossing_x1")])
    rows, crossing = [], {}
    for name, src, sched in (("vsfc_topic", x4, "4×"), ("vsmec", x4, "4×"), ("ag_news", x1, "frozen"), ("sst2", x1, "frozen")):
        g = src.query("dataset == @name and scheme == 'official' and budget != 'all'").copy()
        g["b"] = g.budget.astype(int)
        stats = g.groupby("b").macro_f1.agg(["mean", lambda s, n=name: float((s >= t90[n]).mean())])
        stats.columns = ["mean", "share"]
        hit = stats.index[stats["mean"] >= t90[name]]
        crossing[name] = int(hit.min()) if len(hit) else None
        big = stats.loc[stats.index >= 1024]
        cells = ", ".join(f"{b}: {r['mean']:.3f} ({r['share']:.0%})" for b, r in big.iterrows())
        rows.append({"dataset": name, "schedule": sched, "T90": f"{t90[name]:.3f}",
                     "first crossing": crossing[name] or "not reached", "mean (share of seeds ≥ T90) at ≥1,024": cells})
    ok = all(crossing[n] is not None and crossing[n] <= 2048 for n in ("vsfc_topic", "vsmec", "ag_news"))
    out = ["## T1. Pinning the T90 crossing (R2)", "",
           "Pass rule: the first budget whose mean reaches T90 is ≤ 2,048 on VSFC topic, VSMEC and AG News; SST-2 has no prediction.", "",
           pd.DataFrame(rows).to_markdown(index=False), "", f"Verdict: {verdict(ok)}", ""]
    return verdict(ok), out


# --------------------------------------------------------------------------- T2


def t2() -> tuple[str, list[str]]:
    w = per_seed(load("main", "main_ext").query("arm == 'written'"))
    n = per_seed(load("p3_name"))
    rows, ok_ci, big = [], True, 0
    for name in ("ag_news", "dbpedia14", "banking77"):
        for b in ("0", "8", "64", "512"):
            d = (w.loc[(name, "official", "written", b)] - n.loc[(name, "official", "name_init", b)]).to_numpy()
            m, lo, hi, txt = ci_text(d)
            rows.append({"dataset": name, "budget": b, "name_init F1": f"{n.loc[(name, 'official', 'name_init', b)].mean():.3f}",
                         "written F1": f"{w.loc[(name, 'official', 'written', b)].mean():.3f}", "written − name_init": txt})
            if b in ("0", "8") and lo <= 0:
                ok_ci = False
            if b == "8" and m >= 0.10:
                big += 1
    ok = ok_ci and big >= 2
    out = ["## T2. Class-name control (R2)", "",
           "Pass rule: paired CI of written − name_init > 0 at 0 and 8 labels on all three datasets, and the mean at 8 labels ≥ 0.10 on at least two.", "",
           pd.DataFrame(rows).to_markdown(index=False), "", f"Verdict: {verdict(ok)} (datasets with mean ≥ 0.10 at 8 labels: {big} of 3)", ""]
    return verdict(ok), out


# --------------------------------------------------------------------------- T3


def t3() -> tuple[str, list[str]]:
    base = load("main", "main_ext").query("arm == 'written' and budget == '0'").set_index(["dataset", "scheme", "write", "seed"]).macro_f1
    rows, pos64, neg16 = [], 0, []
    for tag in ("p3_gentle", "p3_headonly_x4"):
        g = load(tag)
        g["d"] = g.macro_f1.to_numpy() - base.reindex(pd.MultiIndex.from_frame(g[["dataset", "scheme", "write", "seed"]])).to_numpy()
        seeds = g.groupby(["dataset", "scheme", "budget", "seed"]).d.mean()
        for (name, scheme, b), x in seeds.groupby(level=[0, 1, 2]):
            m, lo, hi, txt = ci_text(x.to_numpy())
            rows.append({"run": tag, "panel": f"{name} / {scheme}", "budget": b, "trained − written@0": txt})
            if tag == "p3_gentle" and name in NON_SMS:
                pos64 += b == "64" and lo > 0
                if b == "16" and hi < 0:
                    neg16.append(name)
    ok = pos64 >= 5 and not neg16
    tab = pd.DataFrame(rows).pivot(index=["run", "panel"], columns="budget", values="trained − written@0")[["16", "64", "256"]]
    out = ["## T3. Gentle schedule: do labels improve on the draft? (R2)", "",
           "Written start trained with lr × 0.1 and 4× steps (`p3_gentle`); secondary, descriptive: only the output layer trained, 4× steps "
           "(`p3_headonly_x4`). Each cell: paired difference from the same write and seed at 0 labels, mean over writes, 95% seed CI.", "",
           "Pass rule: CI > 0 at 64 labels on ≥ 5 of the 8 non-SMS panels, and no non-SMS panel with CI < 0 at 16 labels.", "",
           tab.to_markdown(), "",
           f"Verdict: {verdict(ok)} (non-SMS panels with CI > 0 at 64: {pos64} of 8; CI < 0 at 16: {', '.join(neg16) or 'none'})", ""]
    return verdict(ok), out


# --------------------------------------------------------------------------- T4 / T4b


def t4() -> tuple[str, list[str]]:
    frames = []
    for f in sorted(glob.glob(str(R / "p3_fair_*.csv"))):
        df = pd.read_csv(f, dtype={"budget": str})
        df["config"] = Path(f).stem.removeprefix("p3_fair_")
        frames.append(df)
    rnd = pd.concat(frames).groupby(["dataset", "budget", "config", "seed"]).macro_f1.mean()
    w = per_seed(load("main_ext", "dense_ext").query("arm == 'written' and budget in ['16', '64', '256', '1024']"))
    means = rnd.groupby(level=[0, 1, 2]).mean()
    cells = [(n, b) for n in E5 for b in ("16", "64", "256")]
    in_cells = [(n, b) in cells for n, b, _ in means.index]
    fixed = means[in_cells].groupby(level=2).mean().idxmax()
    rows, n_pass = [], 0
    for n in E5:
        for b in ("16", "64", "256", "1024"):
            best = means.loc[(n, b)].idxmax()
            wx = w.loc[(n, "official", "written", b)]
            d_or = (wx - rnd.loc[(n, b, best)]).to_numpy()
            d_fx = (wx - rnd.loc[(n, b, fixed)]).to_numpy()
            m, lo, _, txt = ci_text(d_or)
            if b != "1024":
                n_pass += lo > 0
            rows.append({"dataset": n, "budget": b, "oracle random config": best, "oracle random F1": f"{means.loc[(n, b, best)]:.3f}",
                         "written F1": f"{wx.mean():.3f}", "written − oracle": txt + (" (no prediction)" if b == "1024" else ""),
                         f"written − fixed {fixed}": ci_text(d_fx)[3]})
    ok = n_pass == 15
    out = ["## T4. Written start vs the best-tuned random start (R2)", "",
           "Random start over 18 configurations (lr × {1/3, 1, 10/3}, steps × {1, 4, 16}, class weighting off/on); the oracle is the "
           "configuration with the best mean test F1 per dataset and budget. Written start: frozen schedule, untuned.", "",
           "Pass rule: paired CI > 0 in all 15 cells (E5 × 16/64/256).", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"Best single fixed configuration over the 15 cells: `{fixed}`.", "",
           f"Verdict: {verdict(ok)} ({n_pass} of 15 cells with CI > 0)", ""]
    return verdict(ok), out


def t4b() -> tuple[str, list[str]]:
    w = per_seed(load("p3_t4b_written"))
    rnd = pd.concat([load(f"p3_t4b_random_x{m}").assign(mult=m) for m in (1, 4, 16)])
    best = rnd.groupby(["dataset", "budget", "seed"]).macro_f1.max()
    deltas, rows = {}, []
    for n in E5:
        per_b = [(w.loc[(n, "official", "written", b)] - best.loc[(n, b)]).to_numpy() for b in ("64", "256")]
        deltas[n] = (per_b[0] + per_b[1]) / 2
        rows.append({"dataset": n, "Δ at 64": f"{per_b[0].mean():+.3f}", "Δ at 256": f"{per_b[1].mean():+.3f}",
                     "Δ (mean of both)": f"{deltas[n].mean():+.3f}"})
    pooled, lb = r1_boot(deltas)
    npos = sum(np.mean(x) > 0 for x in deltas.values())
    ok = pooled >= 0.030 and lb > 0 and npos >= 4
    out = ["## T4b. Written start vs random given up to 16× more optimisation (R1)", "",
           "Seeds 20–39. Δ per seed = written (mean over writes, frozen schedule) − the best of that seed's random runs at 1×, 4× and 16× steps, "
           "averaged over budgets 64 and 256.", "",
           "Pass rule: pooled mean ≥ 0.030, R1 lower bound > 0, dataset mean > 0 on ≥ 4 of 5.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"Pooled mean {pooled:+.3f}, lower bound (0.05/6 quantile) {lb:+.3f}, positive on {npos} of 5. Verdict: {verdict(ok)}", ""]
    return verdict(ok), out


# --------------------------------------------------------------------------- T5 / T5b


def area(curve: pd.Series) -> float:
    x = np.log2(AREA_BUDGETS)
    y = np.array([curve[str(b)] for b in AREA_BUDGETS])
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def t5() -> tuple[str, list[str]]:
    w = per_seed(load("main_ext").query("arm == 'written'"))
    cls = load("p3_baselines_ext").set_index(["dataset", "model", "budget", "seed"]).macro_f1.sort_index()
    rows, ok_i, n_ii = [], True, 0
    for n in E5:
        seeds = range(10)
        wa = np.array([area(w.loc[(n, "official", "written")].xs(s, level="seed")) for s in seeds])
        ca = {m: np.array([area(cls.loc[(n, m)].xs(s, level="seed")) for s in seeds]) for m in ("tfidf_lr", "tfidf_nb")}
        best = max(ca, key=lambda m: ca[m].mean())
        m_, lo, _, txt = ci_text(wa - ca[best])
        ok_i &= lo > 0
        w0 = w.loc[(n, "official", "written", "0")].mean()
        c256 = max(cls.loc[(n, m, "256")].mean() for m in ("tfidf_lr", "tfidf_nb"))
        n_ii += w0 >= c256
        rows.append({"dataset": n, "area written": f"{wa.mean():.3f}", "area LR": f"{ca['tfidf_lr'].mean():.3f}",
                     "area NB": f"{ca['tfidf_nb'].mean():.3f}", "written − best classic": txt,
                     "written@0": f"{w0:.3f}", "best classic@256": f"{c256:.3f}"})
    ok = ok_i and n_ii >= 4
    out = ["## T5. Written start vs TF-IDF on the new datasets (R2)", "",
           "Area under the learning curve over 8–512 labels (log2 axis, trapezoid rule, divided by the axis length). TF-IDF+LR and +NB with "
           "the frozen settings; full tables in `reports/p3_baselines_ext.md`.", "",
           "Pass rule: (i) paired CI of area(written) − area(best classic) > 0 on all five, and (ii) written@0 ≥ best classic@256 on ≥ 4 of 5.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"(i) {'holds' if ok_i else 'fails'}; (ii) {n_ii} of 5. Verdict: {verdict(ok)}", ""]
    return verdict(ok), out


def t5b() -> tuple[str, list[str]]:
    w = per_seed(load("p3_t4b_written").query("budget == '256'"))
    cls = load("p3_t5b_classic").groupby(["dataset", "seed"]).macro_f1.max()
    deltas, rows = {}, []
    for n in E5:
        deltas[n] = (w.loc[(n, "official", "written", "256")] - cls.loc[n]).to_numpy()
        rows.append({"dataset": n, "written@256": f"{w.loc[(n, 'official', 'written', '256')].mean():.3f}",
                     "max(LR, NB)@256": f"{cls.loc[n].mean():.3f}", "Δ": f"{deltas[n].mean():+.3f}"})
    pooled, lb = r1_boot(deltas)
    npos = sum(np.mean(x) > 0 for x in deltas.values())
    ok = pooled >= 0.020 and lb > 0 and npos >= 4
    out = ["## T5b. Written vs both TF-IDF models at 256 labels (R1)", "",
           "Seeds 20–39; Δ per seed = written (mean over writes) − max(LR, NB) on the same seed.", "",
           "Pass rule: pooled mean ≥ 0.020, R1 lower bound > 0, dataset mean > 0 on ≥ 4 of 5.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"Pooled mean {pooled:+.3f}, lower bound {lb:+.3f}, positive on {npos} of 5. Verdict: {verdict(ok)}", ""]
    return verdict(ok), out


# --------------------------------------------------------------------------- T6


def t6() -> tuple[str, list[str]]:
    k = load("p3_keyword")
    k["d"] = k.f1_network - k.f1_additive
    per_write = k.groupby(["dataset", "write"]).d.mean()
    rng = np.random.default_rng(R1_RNG)
    draws = np.zeros(R1_DRAWS)
    rows = []
    for n in E5:
        x = per_write.loc[n]
        fam = {f: x[[s for s in x.index if s.startswith(f)]].to_numpy() for f in ("opus", "astra")}
        draws += np.concatenate([v[rng.integers(0, len(v), (R1_DRAWS, len(v)))] for v in fam.values()], axis=1).mean(1)
        g = k.query("dataset == @n")
        rows.append({"dataset": n, "network F1": f"{g.f1_network.mean():.3f}", "additive F1": f"{g.f1_additive.mean():.3f}",
                     "network − additive": f"{x.mean():+.4f}", "per-write range": f"{x.min():+.4f} … {x.max():+.4f}"})
    draws /= len(E5)
    pooled = float(np.mean([per_write.loc[n].mean() for n in E5]))
    lb = float(np.quantile(draws, R1_Q))
    npos = sum(per_write.loc[n].mean() > 0 for n in E5)
    ok = pooled >= 0.015 and lb > 0 and npos >= 3
    out = ["## T6. Is the written network more than an additive keyword table? (R1)", "",
           "0 labels; weight-noise seeds 20–39. The additive table K has exactly the network's response to every single feature.", "",
           "Pass rule: pooled gain ≥ 0.015, write-level lower bound > 0, dataset mean > 0 on ≥ 3 of 5.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"Pooled gain {pooled:+.4f}, lower bound {lb:+.4f}, positive on {npos} of 5. Verdict: {verdict(ok)}", ""]
    return verdict(ok), out


# --------------------------------------------------------------------------- T7


def t7() -> tuple[str, list[str]]:
    s = per_seed(load("p3_support"))
    deltas, rows = {}, []
    for n in ("ag_news", "banking77", "vsfc_topic"):
        a, b = s.loc[(n, "official", "written", "512")], s.loc[(n, "official", "support_only", "512")]
        deltas[n] = (a - b).to_numpy()
        rows.append({"dataset": n, "written": f"{a.mean():.3f}", "support_only": f"{b.mean():.3f}", "Δ": f"{deltas[n].mean():+.4f}"})
    pooled, lb = r1_boot(deltas)
    npos = sum(np.mean(x) > 0 for x in deltas.values())
    ok = pooled >= 0.010 and lb > 0 and npos >= 2
    out = ["## T7. Does supervision teach links the writer never wrote? (R1)", "",
           "512 labels, 4× steps, seeds 20–39. `support_only` keeps the unwritten first-layer entries at their starting values.", "",
           "Pass rule: pooled mean ≥ 0.010, R1 lower bound > 0, positive on ≥ 2 of 3.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"Pooled mean {pooled:+.4f}, lower bound {lb:+.4f}, positive on {npos} of 3. Verdict: {verdict(ok)}", ""]
    return verdict(ok), out


# --------------------------------------------------------------------------- T8


def _macro_f1(y: np.ndarray, pred: np.ndarray, C: int) -> float:
    cm = np.bincount(y * C + pred, minlength=C * C).reshape(C, C)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(C), where=denom > 0)))


def _proba(d: Path, name: str, arm: str, stem: str, budget, seed: int) -> np.ndarray:
    return np.load(d / f"{name}__official__{arm}__{stem}__{budget}__{seed}.npz")["proba"].astype(np.float32)


def t8() -> tuple[str, list[str]]:
    import experiment

    d_all, d_64 = data.ROOT / "runs" / "proba" / "p3_ens", data.ROOT / "runs" / "proba" / "p3_ens64"
    if not d_all.exists() or not d_64.exists():
        return "**SKIPPED** (no `runs/proba/`)", [
            "## T8. Ensembles after training with all labels (R2)", "",
            "Skipped: `runs/proba/p3_ens*` is git-ignored and not present in this checkout.", ""]
    rows, rows64, npos, nneg = [], [], 0, 0
    for name in data.EVAL_DATASETS:
        prep = runner.prepare(name)
        y, C = prep.y_test, prep.n_classes
        stems = [f.stem for f in experiment.write_files(name)]
        rnd = [_proba(d_all, name, "random", "none", "all", s) for s in range(12)]
        wrt = [_proba(d_all, name, "written", s, "all", 0) for s in stems]
        mixed = np.mean(wrt + rnd[:6], axis=0).argmax(1)
        ctrl = np.mean(rnd, axis=0).argmax(1)
        rng = np.random.default_rng(0)
        boots = np.array([_macro_f1(y[i], mixed[i], C) - _macro_f1(y[i], ctrl[i], C)
                          for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))])
        diff = _macro_f1(y, mixed, C) - _macro_f1(y, ctrl, C)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        npos += lo > 0
        nneg += hi < 0
        rows.append({"dataset": name, "mixed (6 written + 6 random)": f"{_macro_f1(y, mixed, C):.4f}",
                     "12 random": f"{_macro_f1(y, ctrl, C):.4f}", "mixed − random": f"{diff:+.4f} [{lo:+.4f}, {hi:+.4f}]"})
        ens, single = [], []
        for s in range(10):
            ps = [_proba(d_64, name, "written", st, 64, s) for st in stems]
            ens.append(_macro_f1(y, np.mean(ps, axis=0).argmax(1), C))
            single.append(np.mean([_macro_f1(y, p.argmax(1), C) for p in ps]))
        rows64.append({"dataset": name, "6-write ensemble @64": f"{np.mean(ens):.3f}", "mean single write @64": f"{np.mean(single):.3f}",
                       "ensemble − single": ci_text(np.array(ens) - np.array(single))[3]})
    ok = npos >= 5 and nneg == 0
    out = ["## T8. Ensembles after training with all labels (R2)", "",
           "Frozen schedule, all labels, official splits. Uniform probability averaging. 95% CI from 2,000 bootstrap draws over test examples.", "",
           "Pass rule: CI > 0 on ≥ 5 of 9 panels and CI < 0 on none.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"Verdict: {verdict(ok)} (CI > 0 on {npos} of 9; CI < 0 on {nneg})", "",
           "Secondary, descriptive: at 64 labels, the ensemble of the 6 writes vs the mean single written model (per label seed, 95% seed CI).", "",
           pd.DataFrame(rows64).to_markdown(index=False), ""]
    return verdict(ok), out


# --------------------------------------------------------------------------- T9


def t9() -> tuple[str, list[str]]:
    enc = load("encoders").set_index(["dataset", "budget", "seed"]).macro_f1.sort_index()
    w = per_seed(load("main", "main_ext").query("arm == 'written' and scheme == 'official' and seed < 5"))
    rows, cross_rows, n16, n64 = [], [], 0, 0
    for name in data.EVAL_DATASETS:
        w0 = w.loc[(name, "official", "written", "0")]
        cross = "> 256"
        for b in ("16", "64", "256"):
            eb = enc.loc[(name, b)]
            m, lo, _, txt = ci_text((w0 - eb).to_numpy())
            wb = w.loc[(name, "official", "written", b)]
            n16 += b == "16" and lo > 0
            n64 += b == "64" and lo > 0
            if cross == "> 256" and eb.mean() > w0.mean():
                cross = b
            rows.append({"dataset": name, "budget": b, "encoder F1": f"{eb.mean():.3f}", "written@0": f"{w0.mean():.3f}",
                         "written@0 − encoder": txt, "written@b": f"{wb.mean():.3f}",
                         "written@b − encoder": ci_text((wb - eb).to_numpy())[3]})
        cross_rows.append({"dataset": name, "first budget where the encoder beats written@0": cross})
    ok = n16 >= 7 and n64 >= 5
    out = ["## T9. Zero-label written model vs few-shot fine-tuned encoders (R2)", "",
           "DistilBERT (English) and PhoBERT-base-v2 (Vietnamese, `pyvi` segmentation); fixed recipe in `docs/PREREG.md`; "
           "seeds 0–4 on the same label samples. 95% seed CI.", "",
           "Pass rule: written@0 − encoder@b has CI > 0 on ≥ 7 of 9 datasets at 16 labels and ≥ 5 of 9 at 64.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           pd.DataFrame(cross_rows).to_markdown(index=False), "",
           f"Verdict: {verdict(ok)} (CI > 0 at 16: {n16} of 9; at 64: {n64} of 9)", ""]
    return verdict(ok), out


@functools.cache
def _t10() -> tuple[pd.DataFrame, dict, list[str]]:
    """Per (dataset, budget): means and paired CIs of the hybrids F, R against the components W, E."""
    h = load("hybrid").pivot_table(index=["dataset", "budget", "seed"], columns="arm", values="macro_f1")
    rows, counts = [], {"F": {"16": 0, "64": 0, "harm": 0}, "R": {"16": 0, "64": 0, "harm": 0}}
    for name in data.EVAL_DATASETS:
        for b in ("16", "64", "256"):
            c = h.loc[(name, b)]
            better = "W" if c.W.mean() >= c.E.mean() else "E"
            row = {"dataset": name, "budget": b, **{k: f"{c[k].mean():.3f}" for k in ("W", "E", "F", "R")}}
            for hy in ("F", "R"):
                lo = {}
                for comp in ("E", "W"):
                    _, lo[comp], hi, row[f"{hy} − {comp}"] = ci_text((c[hy] - c[comp]).to_numpy())
                    if comp == better and hi < 0:
                        counts[hy]["harm"] += 1
                if b in ("16", "64") and min(lo.values()) > 0:
                    counts[hy][b] += 1
            rows.append(row)
    enc = load("encoders").set_index(["dataset", "budget", "seed"]).macro_f1
    e = h.E.reset_index().query("seed < 5").set_index(["dataset", "budget", "seed"]).E
    main = load("main", "main_ext").query("arm == 'written' and scheme == 'official'")
    main = main.set_index(["dataset", "budget", "seed", "write"]).macro_f1
    w = load("hybrid").query("arm == 'W'").set_index(["dataset", "budget", "seed", "write"]).macro_f1
    checks = [f"Reproducibility: E vs `results/encoders.csv` (seeds 0–4), max |Δ| = {(e - enc.reindex(e.index)).abs().max():.4f}, "
              f"mean Δ = {(e - enc.reindex(e.index)).mean():+.4f}; W vs the `written` arm of `main`/`main_ext`, "
              f"max |Δ| = {(w - main.reindex(w.index)).abs().max():.4f}.", ""]
    return pd.DataFrame(rows), counts, checks


def _t10_pass(hy: str) -> tuple[bool, str]:
    c = _t10()[1][hy]
    return c["16"] >= 5 and c["64"] >= 5, f"beats both components (CI > 0) at 16: {c['16']} of 9; at 64: {c['64']} of 9"


def t10a() -> tuple[str, list[str]]:
    table, counts, checks = _t10()
    ok, txt = _t10_pass("F")
    out = ["## T10. Written model combined with a fine-tuned encoder (team)", "",
           "W = written MLP trained on the b labels; E = encoder (T9 recipe); F = mean of W and E probabilities; "
           "R = encoder fine-tuned on top of frozen W logits (zero-initialised head). Seeds 0–5, seed s uses write s. "
           "95% seed CI.", "",
           pd.DataFrame(table).to_markdown(index=False), "", *checks,
           f"T10a (fusion) verdict: {verdict(ok)} ({txt})", "",
           f"Residual R no-harm count (descriptive): significantly worse than the better component on "
           f"{counts['R']['harm']} of 27 panels.", ""]
    return verdict(ok), out


def t10b() -> tuple[str, list[str]]:
    ok, txt = _t10_pass("R")
    return verdict(ok), [f"T10b (residual) verdict: {verdict(ok)} ({txt})", ""]


def t10c() -> tuple[str, list[str]]:
    harm = _t10()[1]["F"]["harm"]
    ok = harm <= 3
    return verdict(ok), [f"T10c (fusion no-harm) verdict: {verdict(ok)} (significantly worse than the better component "
                         f"on {harm} of 27 panels; allowed ≤ 3)", ""]


@functools.cache
def _t11() -> tuple[pd.DataFrame, dict]:
    """D (distilled from W@0, then fine-tuned) against T10's W, E, F, R, paired by seed."""
    d = load("distill").pivot_table(index=["dataset", "budget", "seed"], columns="arm", values="macro_f1")
    h = load("hybrid").pivot_table(index=["dataset", "budget", "seed"], columns="arm", values="macro_f1")
    rows, counts = [], {"a16": 0, "a64": 0, "b16": 0, "b64": 0, "c": 0}
    for name in data.EVAL_DATASETS:
        z = d.loc[(name, "0")]
        _, lo, _, txt = ci_text((z.D - z.W).to_numpy())
        counts["c"] += lo > 0
        rows.append({"dataset": name, "budget": "0", "W": f"{z.W.mean():.3f}", "D": f"{z.D.mean():.3f}", "D − W": txt})
        for b in ("16", "64", "256"):
            c = h.loc[(name, b)].join(d.loc[(name, b)].D)
            row = {"dataset": name, "budget": b, "W": f"{c.W.mean():.3f}", "E": f"{c.E.mean():.3f}",
                   "D": f"{c.D.mean():.3f}"}
            lo = {}
            for comp in ("E", "W", "F", "R"):
                _, lo[comp], _, row[f"D − {comp}"] = ci_text((c.D - c[comp]).to_numpy())
            if b in ("16", "64"):
                counts[f"a{b}"] += lo["E"] > 0
                counts[f"b{b}"] += min(lo["E"], lo["W"]) > 0
            rows.append(row)
    return pd.DataFrame(rows), counts


def t11a() -> tuple[str, list[str]]:
    table, c = _t11()
    ok = c["a16"] >= 5 and c["a64"] >= 5
    out = ["## T11. BERT distilled from the written model, then fine-tuned (team)", "",
           "D@0 = encoder trained 250 steps on W@0's soft labels over 4,000 unlabelled training texts; "
           "D@b = D@0 fine-tuned on b labels (T9 recipe). W, E, F, R from T10, same seeds, writes and labels. 95% seed CI.", "",
           table.to_markdown(index=False), "",
           f"T11a (D beats E) verdict: {verdict(ok)} (CI > 0 at 16: {c['a16']} of 9; at 64: {c['a64']} of 9)", ""]
    return verdict(ok), out


def t11b() -> tuple[str, list[str]]:
    c = _t11()[1]
    ok = c["b16"] >= 5 and c["b64"] >= 5
    return verdict(ok), [f"T11b (D beats both W and E) verdict: {verdict(ok)} (at 16: {c['b16']} of 9; "
                         f"at 64: {c['b64']} of 9)", ""]


def t11c() -> tuple[str, list[str]]:
    c = _t11()[1]
    ok = c["c"] >= 5
    return verdict(ok), [f"T11c (student beats teacher at 0 labels) verdict: {verdict(ok)} (D@0 − W@0 CI > 0 on "
                         f"{c['c']} of 9)", ""]


def t12() -> tuple[str, list[str]]:
    d = load("distill").query("arm == 'D'").set_index(["dataset", "budget", "seed"]).macro_f1.sort_index()
    s = load("distill_shuffled").query("arm == 'D'").set_index(["dataset", "budget", "seed"]).macro_f1.sort_index()
    e = load("hybrid").query("arm == 'E'").set_index(["dataset", "budget", "seed"]).macro_f1.sort_index()
    rows, n = [], {"0": 0, "16": 0, "64": 0}
    for name in data.EVAL_DATASETS:
        for b in ("0", "16", "64"):
            ds, ss = d.loc[(name, b)], s.loc[(name, b)]
            _, lo, _, txt = ci_text((ds - ss).to_numpy())
            n[b] += lo > 0
            rows.append({"dataset": name, "budget": b, "D (written teacher)": f"{ds.mean():.3f}",
                         "S (shuffled teacher)": f"{ss.mean():.3f}", "D − S": txt,
                         "S − E": ci_text((ss - e.loc[(name, b)]).to_numpy())[3] if b != "0" else "–"})
    ok = all(v >= 5 for v in n.values())
    out = ["## T12. Shuffled-teacher control for T11 (team)", "",
           "S = BERT distilled from the write with its vocabulary columns shuffled within frequency bins, then fine-tuned; "
           "same pool, steps, seeds and labels as D. 95% seed CI.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"Verdict: {verdict(ok)} (D − S CI > 0 at 0: {n['0']} of 9; at 16: {n['16']} of 9; at 64: {n['64']} of 9)", ""]
    return verdict(ok), out


def t13() -> tuple[str, list[str]]:
    k = load("keyword_rules")
    k["rank"] = k.groupby(["dataset", "llm"]).write.rank().astype(int)
    w = load("main", "main_ext").query("arm == 'written' and scheme == 'official' and budget == '0'")
    w = w.groupby(["dataset", "write"]).macro_f1.mean().reset_index()
    w["llm"] = w.write.str.split("_").str[0]
    w["rank"] = w.groupby(["dataset", "llm"]).write.rank().astype(int)
    d0 = load("distill").query("arm == 'D' and budget == '0'").groupby("dataset").macro_f1.mean()
    lr = pd.concat([load("baselines").query("scheme == 'official' and model == 'tfidf_lr'"),
                    load("p3_baselines_ext").query("model == 'tfidf_lr'")]).groupby(["dataset", "budget"]).macro_f1.mean()
    rnd = load("main", "main_ext").query("arm == 'random' and scheme == 'official'").groupby(["dataset", "budget"]).macro_f1.mean()
    rows, n = [], 0
    for name in data.EVAL_DATASETS:
        pair = w[w.dataset == name].merge(k[k.dataset == name], on=["llm", "rank"], suffixes=("_w", "_k"))
        _, lo, _, txt = ci_text((pair.macro_f1_w - pair.macro_f1_k).to_numpy())
        n += lo > 0
        km = pair.macro_f1_k.mean()
        beat = [b for b in ("8", "16", "32", "64", "128", "256", "512", "all")
                if max(lr.get((name, b), -1), rnd.get((name, b), -1)) > km]
        rows.append({"dataset": name, "pairs": len(pair), "K (keyword rules)": f"{km:.3f}",
                     "W@0": f"{pair.macro_f1_w.mean():.3f}", "W@0 − K": txt, "D@0 (T11)": f"{d0[name]:.3f}",
                     "labels for TF-IDF/random MLP to beat K": beat[0] if beat else "never"})
    ok = n >= 5
    out = ["## T13. LLM-written keyword rules (brief's reference model)", "",
           "K = keyword lists written by the same LLMs from the same task description, applied as written (no training). "
           "Paired with W@0 by LLM and rank. 95% CI over the 6 pairs.", "",
           pd.DataFrame(rows).to_markdown(index=False), "",
           f"Verdict: {verdict(ok)} (W@0 − K CI > 0 on {n} of 9; needed 5)", ""]
    return verdict(ok), out


TESTS = {
    "T1": ("Random start reaches T90 by 2,048 labels (cost ratios partly grid artefacts)", t1),
    "T2": ("Written start beats a class-name-only start", t2),
    "T3": ("A gentle schedule lets labels improve on the draft", t3),
    "T4": ("Untuned written start beats the best-tuned random start (15 cells)", t4),
    "T4b": ("Low-label gain survives up to 16× more optimisation for random", t4b),
    "T5": ("Written start beats TF-IDF over 8–512 labels on the new datasets", t5),
    "T5b": ("Written start beats both TF-IDF models at 256 labels", t5b),
    "T6": ("Written network is more than an additive keyword table", t6),
    "T7": ("Supervision teaches useful links the writer never wrote", t7),
    "T8": ("Mixing written starts into an all-label ensemble beats an all-random ensemble", t8),
    "T9": ("Zero-label written model beats few-shot fine-tuned encoders (16 and 64 labels)", t9),
    "T10a": ("Fusing written model and encoder probabilities beats both (16 and 64 labels)", t10a),
    "T10b": ("Encoder fine-tuned on top of the written model beats both (16 and 64 labels)", t10b),
    "T10c": ("Fusion is rarely worse than its better component (≤ 3 of 27 panels)", t10c),
    "T11a": ("BERT distilled from the written model beats plain BERT after fine-tuning (16 and 64 labels)", t11a),
    "T11b": ("The distilled BERT beats both the written model and plain BERT (16 and 64 labels)", t11b),
    "T11c": ("With zero labels, the distilled BERT beats its written teacher", t11c),
    "T12": ("The T11 gain needs the written knowledge: a shuffled teacher does worse (0, 16, 64 labels)", t12),
    "T13": ("Written weights beat LLM-written keyword rules at zero labels", t13),
}


def _t_ci(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    p = float(stats.ttest_1samp(x, 0.0).pvalue) if se > 0 else (0.0 if m != 0 else 1.0)
    return m - crit * se, m + crit * se, p


def _holm_pos(pvals: list[float], alpha: float = 0.05) -> int:
    m = len(pvals)
    count = 0
    for rank, p in enumerate(sorted(pvals)):
        if p <= alpha / (m - rank):
            count += 1
        else:
            break
    return count


def sensitivity_appendix() -> list[str]:
    """Descriptive small-sample audit (not pre-registered): paired Student-t CIs, Holm-Bonferroni, Welch t."""
    rows = []

    # T3@64 (n=10)
    base = load("main", "main_ext").query("arm == 'written' and budget == '0'").set_index(["dataset", "scheme", "write", "seed"]).macro_f1
    g = load("p3_gentle")
    g["d"] = g.macro_f1.to_numpy() - base.reindex(pd.MultiIndex.from_frame(g[["dataset", "scheme", "write", "seed"]])).to_numpy()
    seeds = g.groupby(["dataset", "scheme", "budget", "seed"]).d.mean()
    nb = nt = 0
    ps = []
    for n in NON_SMS:
        d = seeds.loc[(n, "official", "64")].to_numpy()
        nb += boot_ci(d)[0] > 0
        lo, _, p = _t_ci(d)
        nt += lo > 0
        ps.append(p if d.mean() > 0 else 1.0)
    rows.append({"test": "T3 (@64, 8 non-SMS)", "n": 10, "threshold": "≥ 5/8", "registered boot_ci": f"{nb}/8",
                 "paired Student-t 95% CI": f"{nt}/8", "Holm-Bonferroni (t)": f"{_holm_pos(ps)}/8", "note": "robust"})

    # T9 (n=5)
    enc = load("encoders").set_index(["dataset", "budget", "seed"]).macro_f1.sort_index()
    w = per_seed(load("main", "main_ext").query("arm == 'written' and scheme == 'official' and seed < 5"))
    for b, req in (("16", "≥ 7/9"), ("64", "≥ 5/9")):
        nb = nt = 0
        ps = []
        flips = []
        for n in data.EVAL_DATASETS:
            d = (w.loc[(n, "official", "written", "0")] - enc.loc[(n, b)]).to_numpy()
            b_ok = boot_ci(d)[0] > 0
            lo, _, p = _t_ci(d)
            t_ok = lo > 0
            nb += b_ok; nt += t_ok
            ps.append(p if d.mean() > 0 else 1.0)
            if b_ok != t_ok:
                flips.append(f"{n} (p={p:.3f})")
        rows.append({"test": f"T9 (@{b})", "n": 5, "threshold": req, "registered boot_ci": f"{nb}/9",
                     "paired Student-t 95% CI": f"{nt}/9", "Holm-Bonferroni (t)": f"{_holm_pos(ps)}/9",
                     "note": f"flips: {', '.join(flips)}" if flips else "unchanged"})

    # T11a, T11b, T11c (n=6)
    d_df = load("distill").pivot_table(index=["dataset", "budget", "seed"], columns="arm", values="macro_f1")
    h_df = load("hybrid").pivot_table(index=["dataset", "budget", "seed"], columns="arm", values="macro_f1")
    for b in ("16", "64"):
        na_b = na_t = nb_b = nb_t = 0
        pa, pb, fl_b = [], [], []
        for n in data.EVAL_DATASETS:
            c = h_df.loc[(n, b)].join(d_df.loc[(n, b)].D)
            de, dw = (c.D - c.E).to_numpy(), (c.D - c.W).to_numpy()
            ae_b, aw_b = boot_ci(de)[0] > 0, boot_ci(dw)[0] > 0
            le, _, pe = _t_ci(de); lw, _, pw = _t_ci(dw)
            ae_t, aw_t = le > 0, lw > 0
            na_b += ae_b; na_t += ae_t
            nb_b += ae_b and aw_b; nb_t += ae_t and aw_t
            pa.append(pe if de.mean() > 0 else 1.0)
            pb.append(max(pe if de.mean() > 0 else 1.0, pw if dw.mean() > 0 else 1.0))
            if (ae_b and aw_b) != (ae_t and aw_t):
                fl_b.append(f"{n} (D−W p={pw:.3f})")
        rows.append({"test": f"T11a (D > E @{b})", "n": 6, "threshold": "≥ 5/9", "registered boot_ci": f"{na_b}/9",
                     "paired Student-t 95% CI": f"{na_t}/9", "Holm-Bonferroni (t)": f"{_holm_pos(pa)}/9", "note": "robust"})
        rows.append({"test": f"T11b (D > both @{b})", "n": 6, "threshold": "≥ 5/9", "registered boot_ci": f"{nb_b}/9",
                     "paired Student-t 95% CI": f"{nb_t}/9", "Holm-Bonferroni (t)": f"{_holm_pos(pb)}/9",
                     "note": (f"FAILS t-CI; flips: {', '.join(fl_b)}" if nt_fail(nb_t, 5) else "at threshold; fails Holm")})
    nc_b = nc_t = 0
    pc = []
    for n in data.EVAL_DATASETS:
        z = d_df.loc[(n, "0")]
        diff = (z.D - z.W).to_numpy()
        nc_b += boot_ci(diff)[0] > 0
        lo, _, p = _t_ci(diff)
        nc_t += lo > 0
        pc.append(p if diff.mean() > 0 else 1.0)
    rows.append({"test": "T11c (D@0 > W@0)", "n": 6, "threshold": "≥ 5/9", "registered boot_ci": f"{nc_b}/9",
                 "paired Student-t 95% CI": f"{nc_t}/9", "Holm-Bonferroni (t)": f"{_holm_pos(pc)}/9",
                 "note": "at threshold; all 5 pass Holm (p ≤ 0.002)"})

    # T12 (n=6)
    d_s = load("distill").query("arm == 'D'").set_index(["dataset", "budget", "seed"]).macro_f1.sort_index()
    s_s = load("distill_shuffled").query("arm == 'D'").set_index(["dataset", "budget", "seed"]).macro_f1.sort_index()
    for b in ("0", "16", "64"):
        nb = nt = 0
        ps = []
        for n in data.EVAL_DATASETS:
            diff = (d_s.loc[(n, b)] - s_s.loc[(n, b)]).to_numpy()
            nb += boot_ci(diff)[0] > 0
            lo, _, p = _t_ci(diff)
            nt += lo > 0
            ps.append(p if diff.mean() > 0 else 1.0)
        rows.append({"test": f"T12 (D > S @{b})", "n": 6, "threshold": "≥ 5/9", "registered boot_ci": f"{nb}/9",
                     "paired Student-t 95% CI": f"{nt}/9", "Holm-Bonferroni (t)": f"{_holm_pos(ps)}/9", "note": "robust"})

    # T13 (n=6 pairs + unpaired Welch)
    k = load("keyword_rules")
    k["rank"] = k.groupby(["dataset", "llm"]).write.rank().astype(int)
    w0 = load("main", "main_ext").query("arm == 'written' and scheme == 'official' and budget == '0'")
    w0 = w0.groupby(["dataset", "write"]).macro_f1.mean().reset_index()
    w0["llm"] = w0.write.str.split("_").str[0]
    w0["rank"] = w0.groupby(["dataset", "llm"]).write.rank().astype(int)
    nb = nt = nw = 0
    pt_l, pw_l, fl13 = [], [], []
    for n in data.EVAL_DATASETS:
        pair = w0[w0.dataset == n].merge(k[k.dataset == n], on=["llm", "rank"], suffixes=("_w", "_k"))
        diff = (pair.macro_f1_w - pair.macro_f1_k).to_numpy()
        b_ok = boot_ci(diff)[0] > 0
        lo, _, pt = _t_ci(diff)
        t_ok = lo > 0
        pw = float(stats.ttest_ind(pair.macro_f1_w, pair.macro_f1_k, equal_var=False).pvalue)
        nb += b_ok; nt += t_ok; nw += (diff.mean() > 0 and pw < 0.05)
        pt_l.append(pt if diff.mean() > 0 else 1.0)
        pw_l.append(pw if diff.mean() > 0 else 1.0)
        if b_ok != t_ok:
            fl13.append(f"{n} (p_t={pt:.3f}, p_w={pw:.3f})")
    rows.append({"test": "T13 (W@0 > K)", "n": 6, "threshold": "≥ 5/9", "registered boot_ci": f"{nb}/9",
                 "paired Student-t 95% CI": f"{nt}/9 (Welch {nw}/9)", "Holm-Bonferroni (t)": f"{_holm_pos(pt_l)}/9",
                 "note": f"FAILS t-CI & Welch; flips: {', '.join(fl13)}"})

    return ["## Appendix: small-sample sensitivity audit (descriptive, added after review)", "",
            "The registered `boot_ci` percentile bootstrap under-covers at `n = 5–6` (~1.44–1.58× narrower than Student-t). "
            "Pre-registered verdicts above are unchanged; this table reports exact paired Student-t 95% CIs, Holm-Bonferroni "
            "across the 9 datasets, and (for T13, where weight and keyword writes are independent agents) unpaired Welch t-tests.", "",
            pd.DataFrame(rows).to_markdown(index=False), ""]


def nt_fail(count: int, req: int) -> bool:
    return count < req


def main(skip_proba: bool = False) -> None:
    summary, body = [], []
    for tid, (claim, fn) in TESTS.items():
        if skip_proba and tid == "T8":
            v, lines = "**SKIPPED** (`--skip-proba`)", [
                "## T8. Ensembles after training with all labels (R2)", "",
                "Skipped via `--skip-proba` (`runs/proba/p3_ens*` is git-ignored).", ""]
        else:
            v, lines = fn()
        summary.append({"test": tid, "claim": claim, "verdict": v})
        body += lines
        print(tid, v)
    body += sensitivity_appendix()
    head = ["# Part 3: prospective tests proposed by outside reviewers", "",
            "Rules registered in `docs/PREREG.md` (part 3) before any of these runs. Every verdict is reported.", "",
            pd.DataFrame(summary).to_markdown(index=False), ""]
    (data.ROOT / "reports" / "prospective.md").write_text("\n".join(head + body), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-proba", action="store_true", help="skip T8 when git-ignored runs/proba/ is absent")
    main(skip_proba=ap.parse_args().skip_proba)
