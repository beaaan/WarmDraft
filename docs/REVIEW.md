# Independent Review of WarmDraft-VN

**Review date:** 2026-11-21  
**Scope:** Full forensic audit of pre-registration integrity, statistics, leakage/fairness, code correctness, claims vs. evidence, and process records prior to the CS114 final report (deadline 3 Dec 2026).  
**Constraint compliance:** No files in `results/`, `writes/`, `keywords/`, or existing rule text in `docs/PREREG.md` were altered. Dated review notes were appended only to the change-log sections of `docs/PREREG.md` (see §4).

---

## Executive summary

The core pipeline is unusually clean and reproducible: `scripts/prospective.py` and `scripts/error_analysis.py` regenerate `reports/prospective.md` and `reports/error_analysis.md` bit-for-bit, cached feature matrices align identically with raw splits across all 12 dataset/scheme pairs, and the vocabulary pool has zero test-ID overlap. The central low-label bag-of-words result (written weights beat random initialization and tuned random/TF-IDF baselines on macro-F1 at 8–256 labels on most tasks, and the gain vanishes under word-column shuffling) is **solid**.

However, this review found **3 Critical**, **6 High**, **5 Medium**, and **2 Low** issues that materially affect the planned report story:

1. **Omitted co-primary metrics (`PR-AUC`, `recall@5%FPR`) reverse the VI SMS result:** On `vi_sms/official`, `written` loses to `random` on both `PR-AUC` (−0.065) and `recall@5%FPR` (−0.064) at **every budget including 8 labels** (and loses on `heldout_batch` at 8–16 labels). The headline *"beats random on all 11 panels at 8 labels"* holds only for macro-F1.
2. **Small-sample percentile bootstrap (`n = 5–6`) under-covers and flips headline verdicts T11b and T13 (plus T9@16):** Under standard paired Student-t 95% CIs (`df = 5`), **T11b** (*"strongest result of the project"*, D beats both W and E) drops from 6/9 to **4/9 at 16 labels (FAIL)** (and 3/9 at both 16 and 64 under Holm-Bonferroni), while **T13** (W@0 beats keyword rules K) drops from 6/9 to **4/9 (FAIL)** under both paired t-CI and the more appropriate unpaired Welch t-test. **T11a** (D beats E: 8/9, 7/9) and **T11c** (D@0 beats W@0: 5/9, exact threshold) survive paired t-CI and Holm-Bonferroni.
3. **Three silent implementation/evaluation flaws:**
   - **Rule S (`select`)** silently short-circuits to `random` (`0% written`) on all 5 extension datasets because `np.bincount(y[:16]).min() < 2`.
   - **T10b (`R`, residual encoder)** trains on in-sample logits of `W` already overfit to the same `idx` (88–100% train accuracy, CE 0.013–0.228), starving the encoder of gradients.
   - **T13 (keyword rules)** compares vocabulary-informed weights against vocabulary-free keyword rules whose prompt (`"Punctuation is dropped"`) conflicts with `text.tokens()` splitting on apostrophes (243 dead contractions + 85 silently dropped >3-token keywords on Banking77).
4. **Overstated tuning/robustness/control claims:** Freezing `C = 10000` for TF-IDF+LR and `min_steps = 30` for the MLP **handicapped** (not favoured) baselines on multi-class tasks; reusing frozen `T90 = 0.357` on VSMEC under 4× training masks a collapse of the `305×`/`84×` ratio to `~5.3×` under a self-consistent 4× `T90 = 0.424`; T12's shuffled teacher actively poisons BERT (`S < E` on 5 panels) rather than isolating benign unlabelled exposure; and `error_analysis.py:wrong_sign` ignores ReLU, inflating `<url>`'s median push on VI SMS from `+1.63` (5/6 writes) to `+4.35` (6/6).

---

## 1. Severity-ranked findings

### Critical

#### C1. Omitted co-primary metric (`PR-AUC`) and secondary metric (`recall@5%FPR`) contradict the headline low-label win on VI SMS
- **Claim / files:** `docs/HANDOFF.md` §2 (*"At 8 labels it beats random on all 11 panels"*); `PLAN.md` L119–122 (declares macro-F1 and PR-AUC as main metrics, and `recall_at_5fpr` on VI SMS as secondary); `results/main.csv`, `results/main_ext.csv`, `docs/PROGRESS.md`.
- **What is wrong:** `pr_auc` and `recall_at_5fpr` were computed for every run in `results/main.csv` and `results/main_ext.csv`, yet **never surfaced in any report table or in `docs/PROGRESS.md`**. On the primary dataset (`vi_sms/official`), `written` **loses to `random`** on both `PR-AUC` and `recall_at_5fpr` at every budget, including 8 labels; on `vi_sms/heldout_batch`, `written` also loses on both metrics at 8 and 16 labels. The +0.08/+0.09 macro-F1 win at 8 labels on VI SMS reflects threshold/class-balance calibration (an 8-label random MLP collapses toward majority `ham` at default argmax 0.5), **not** superior spam-vs-ham ranking.
- **Evidence:** From `results/main.csv` (`audit_prauc.py`), mean paired `written − random`:
  - `vi_sms / official` `pr_auc`: **−0.065** (8), **−0.084** (16), **−0.069** (64), **−0.059** (256), **−0.055** (all).
  - `vi_sms / official` `recall_at_5fpr`: **−0.064** (8: 0.162 vs 0.225), **−0.101** (16: 0.214 vs 0.315), **−0.058** (64), **−0.012** (256), **−0.066** (all).
  - `vi_sms / heldout_batch` `pr_auc`: **−0.070** (8), **−0.149** (16), +0.018 (64), +0.012 (256), **−0.043** (all).
  - `vi_sms / heldout_batch` `recall_at_5fpr`: **−0.076** (8: 0.130 vs 0.206), **−0.303** (16: 0.301 vs 0.603), +0.093 (64), −0.029 (256), −0.001 (all).
  - On all other 9 panels (`vi_sms/dedup_grouped` + 8 non-SMS datasets), `PR-AUC` agrees with macro-F1 (+0.028 to +0.672 at 8 labels).
- **Fix / wording change:** Report `PR-AUC` (all 11 panels) and `recall_at_5fpr` (all 3 VI SMS splits) in the report's evaluation section. Qualify the headline to *"At 8 labels, written beats random on **macro-F1** on all 11 panels (+0.08 to +0.73), and on **PR-AUC** on 9 of 11 (losing on VI SMS official and held-out batches, where wrong link priors hurt score ranking even at 8 labels)."*

#### C2. Small-sample percentile bootstrap (`n = 5–6`) severely under-covers and flips T11b, T13, and T9@16 under exact small-sample inference
- **Claim / files:** `scripts/summarize.py` L20–23 (`boot_ci`); `scripts/prospective.py` (`t9`, `_t10`, `_t11`, `t12`, `t13`); `reports/prospective.md`; `docs/PROGRESS.md` L178–186, L198.
- **What is wrong:** `boot_ci` computes a raw percentile bootstrap over `n = 5` (T9) or `n = 6` (T10–T13) paired values. For small `n`, the bootstrap mean's variance is shrunk by `(n−1)/n` and uses ~1.96 quantiles instead of Student-t critical values (`t_{4,0.975} = 2.776`, `t_{5,0.975} = 2.571`), making CIs **~1.44× too narrow at `n = 6`** and **~1.58× too narrow at `n = 5`**. Furthermore: (a) no multiple-comparison correction is applied across the 9 datasets (unlike R1's Bonferroni rule); (b) in T10–T12, seeds `0–2` always use Astra writes and `3–5` always use Opus writes, confounding seed resampling with writer family; (c) all seed CIs ignore test-set sampling variance (significant on small test sets `vi_ocd` n=549, `vi_sms` n=597, `vsmec` n=693, `sst2` n=872).
- **Evidence (`audit_all.py` §4 & `audit_testboot.py`):**
  - **T11b (threshold ≥ 5/9 at both 16 and 64):**
    - At `b = 16`: `vsfc_topic` (`D−W = +0.0267`, `boot_lo = +0.0097` → **paired `t_lo = −0.0010`, `p = 0.0559`**) and `vsmec` (`D−W = +0.0139`, `boot_lo = +0.0008` → **paired `t_lo = −0.0046`, `p = 0.1108`**) both cross zero. Pass count drops from **6/9 to 4/9 (FAIL)**.
    - At `b = 64`: paired t-CI stays **5/9** (exact threshold; `sst2` `D−E` barely clears at `t_lo = +0.0013, p = 0.0463`).
    - Under Holm-Bonferroni across the 9 datasets: **3/9 at `b = 16` and 3/9 at `b = 64` (FAIL)**.
  - **T13 (threshold ≥ 5/9):**
    - Under paired t-CI (`df = 5`, registered pairing): `vsfc_topic` (`+0.0423`, `t = [−0.0060, +0.0907], p = 0.0740`) and `vihsd` (`+0.0410`, `t = [−0.0001, +0.0822], p = 0.0505`) flip, dropping pass count from **6/9 to 4/9 (FAIL)**.
    - Because the `k`-th weight write and `k`-th keyword write come from independent agents (no genuine pairing), an **unpaired Welch t-test** is more appropriate; it also yields **4/9 (FAIL)** (`vsfc_topic p = 0.0543`, `vihsd p = 0.0563`). Across all `3! × 3! = 36` arbitrary within-LLM pairings, paired t-CI gives 4–6/9 (failing `< 5` in 8 of 36 pairings).
  - **T9 at 16 labels (threshold ≥ 7/9):** `sst2` (`p = 0.1141`) and `ag_news` (`p = 0.2442`) flip under `df = 4` paired t-CI, dropping T9@16 from **7/9 to 5/9** (so *neither* the 16- nor 64-label condition holds).
  - **What survives intact:** **T3** (`5/8`, `n = 10`), **T11a** (`8/9` at 16, `7/9` at 64; Holm `8/9`, `6/9`), **T11c** (`5/9`, exact threshold; all 5 passing datasets have `p_t ≤ 0.0020`, exact sign-flip `p = 0.03125`, and survive Holm-Bonferroni — though `vsmec` `p_t = 0.073` and `vihsd` `p_t = 0.131` are *not* significantly negative under t-CI), and **T12** (`9/9, 8/9, 8/9`, Holm `9/9, 8/9, 8/9`).
  - **Test-set sampling error (`audit_testboot.py`):** On `vi_ocd` (`n_test = 549`), the 6-seed mean of `T11c` (`D@0 − W@0 = +0.0329`) has test-set bootstrap CI `[+0.0172, +0.0483]` (width `0.031`, >3× wider than the seed-only CI `[+0.027, +0.036]` of width `0.009`); on `vsmec` (`n_test = 693`), `T11b@64` `D−W` has test-set CI `[+0.017, +0.081]` (width `0.063`) on top of seed CI width `0.055`.
- **Fix / wording change:** Keep the pre-registered `boot_ci` verdicts as scored, but **report paired Student-t CIs alongside them** (and Welch t-tests for T13) in the report. Soften T11b from *"strongest result of the project"* to: *"Distilling the written draft into BERT reliably outperforms plain few-shot BERT (T11a: 7–8/9 datasets) and beats its own teacher at zero labels on 5/9 (T11c), while beating both W and E simultaneously (T11b) is borderline at `n = 6` seeds (passes under the registered percentile bootstrap [6/9 at 16, 5/9 at 64], drops to 4/9 at 16 under a paired t-CI)."* Similarly caveat T13 as borderline (`6/9` bootstrap, `4/9` t-test).

#### C3. Silent bug breaks Rule S (`select`) on all five extension datasets (`0% written`), omitted from `PROGRESS.md`
- **Claim / files:** `scripts/experiment.py` L118–124, L230; `reports/economics.md` L175–184, L239–253; `docs/PROGRESS.md` L118.
- **What is wrong:** `_select_written()` slices the first `SELECT_N = 16` stratified labels and runs `k = min(4, int(np.bincount(y).min()))`; if `k < 2`, it silently returns `False` (`random`) without running cross-validation. On **all five extension datasets**, the rarest class in the first 16 labels has 0 (`banking77`) or 1 (`vsfc_topic`, `vsmec`, `vihsd`, `dbpedia14`) example on every single seed `0–9`, so Rule S picks **`0% written`** across the entire extension. Because L230 also skips `budget == "all"` for `select`, Strategy S is printed as `"not reached"` on all five new datasets in `reports/economics.md`. Meanwhile `docs/PROGRESS.md` L118 reports only `"It picks the written start in 58–98% of runs"` (the original 6 panels).
- **Evidence:** `audit_all.py` §1 (`b=16 np.bincount(y).min()` = `1` for `vsfc_topic`, `vsmec`, `vihsd`, `dbpedia14`, and `0` for `banking77` on all 10 seeds) and `reports/economics.md` L244–253 (`0% written` on all 5 new datasets).
- **Fix / wording change:** Logged in `docs/PREREG.md` Part 1 change log. In the report, restrict Rule S conclusions explicitly to the 6 original panels (where 16 labels yield ≥4 examples per class), and state that 4-fold CV on 16 labels is mathematically undefined for `C ≥ 4` imbalanced or many-class tasks and therefore fell back to `random` on all 5 extension datasets.

---

### High

#### H1. T13 (weights vs keyword rules) has a vocabulary-access asymmetry and a contraction-tokenization prompt bug
- **Claim / files:** `src/warmdraft/keywords.py` L38, L94–95; `docs/PREREG.md` L273–289; `docs/PROGRESS.md` L186; `keywords/*/*.json`.
- **What is wrong:**
  1. **Information asymmetry:** Weight writers saw the 2,000-term corpus vocabulary (`writes/<ds>/prompt.md`), including dataset-specific tokenization (`n t`, `does n`, `is n` on SST-2), corpus PII masks (`<tb>`, `<qc>`, `<number>` on VI SMS), and Wikipedia boilerplate (`gmina`, `voivodeship`, `arctiidae`, `gastropod`, `uss`, `hms` on DBpedia-14). Keyword writers saw **no vocabulary** — consequently 36.5% (VI SMS), 30.6% (ViOCD), 46.0% (Banking77), and 53.2% (VSMEC) of their accepted keywords never occur in the test set.
  2. **Prompt vs tokenizer mismatch:** `keywords.py` L38 tells LLMs `"Punctuation is dropped"`, which implies `"don't"` → `"dont"`, whereas `text.tokens()` splits on apostrophes (`"don't"` → `["don", "t"]`; SST-2 raw texts even use PTB `"do n't"` → `["do", "n", "t"]`). On Banking77 (581/3,080 test texts have apostrophe contractions), Astra wrote **243 dead unspaced contraction keywords** (`hasnt`, `cant`, `dont`, `didnt`, …), and `keywords.parse` silently dropped **85 keywords** exceeding 3 tokens (plus 14 on VI SMS, 12 on VSFC, e.g. `"cơ sở vật chất"`).
- **Evidence:** `audit_extra.py` §A & §B; `task-105`. Fixing unspaced contractions alone raises Banking77 `K` by only `+0.0067` (0.4269 → 0.4335 vs W@0 0.596) and SST-2 by `+0.0029` (0.5670 → 0.5699 vs W@0 0.682), so the contraction bug is minor compared with the vocabulary-access asymmetry (and the `n=6` t-test failure in C2).
- **Fix / wording change:** Frame T13 honestly as comparing *"weights written with the 2,000-term unlabelled corpus vocabulary"* against *"vocabulary-free keyword rules"*, note the apostrophe-tokenization mismatch and silent >3-token drops, and avoid claiming weights intrinsically beat keyword rules under matched inputs (especially given T6's failure).

#### H2. T10b (Residual R) fails due to an in-sample stacking bug, not a fair test of residual fine-tuning
- **Claim / files:** `scripts/hybrid.py` L46–47, L59–60; `docs/PROGRESS.md` L180; `docs/PREREG.md` L214–217.
- **What is wrong:** `hybrid.py` trains `W` on `idx` and then passes `W`'s **in-sample** logits on the exact same `idx` as the frozen `prior_train` to `R`. Because the 2,000-feature MLP overfits 16–256 examples, `W` already achieves near-zero training cross-entropy on `idx`, starving `R` of gradients. `PROGRESS.md` L180 lists this as `"Likely cause (not tested)"`; it is now verified.
- **Evidence (`audit_all.py` §5D, seed 0):** W's in-sample performance on `idx`:
  - `ag_news`: **100% acc**, `CE = 0.013` (`mean p_true = 0.987–0.988`) at 16 & 64; `98.8%`, `CE = 0.042` at 256.
  - `dbpedia14`: **100% acc**, `CE = 0.026–0.036` (`p = 0.972–0.979`) at 16 & 64; `99.6%`, `CE = 0.039` at 256.
  - `sst2`: **100% acc**, `CE = 0.092` at 16; `93.8%`, `CE = 0.136` at 64.
  - `vsfc_topic`: **100% acc**, `CE = 0.073` at 16; `95.3%`, `CE = 0.136` at 64.
  - `vi_sms`: `87.5–94.5% acc`, `CE = 0.094–0.228`.
- **Fix / wording change:** Logged in `docs/PREREG.md` T10 section. In the report, present T10b's failure as a confirmed **in-sample stacking pitfall** (fitting a residual model on top of a base model's in-sample predictions on the same tiny sample). State that residual fine-tuning on top of `W@0` or out-of-fold `W` logits remains untested future work.

#### H3. The "tuning on English SMS favours the baseline" claim is empirically false on the multi-class evaluation datasets
- **Claim / files:** `C:/Users/bean/Downloads/English.md` L65; `PLAN.md` L74; `configs/frozen.json`; `docs/PROGRESS.md` L101; `docs/HANDOFF.md` §5.3.
- **What is wrong:** Tuning once on binary `en_sms` froze two hyperparameters that actively **handicapped** baselines on multi-class datasets:
  1. **TF-IDF + LR froze `C = 10000.0`** (the top grid edge, beating default `C = 1.0` on `en_sms` by only `0.0031`: `0.7309` vs `0.7278`). Nearly unregularized LR loses **0.044–0.092 macro-F1** against standard `C = 1.0` on multi-class low budgets (causing the non-monotonic dip at 16 labels on SST-2 `0.373` and DBpedia `0.140`).
  2. **Random MLP froze `min_steps = 30, epochs = 5`**, which severely under-trained random starts on multi-class tasks — not only at low budgets (T4 showed tuning random MLP adds +0.15–0.22 on E5 at 64–256 labels), but **also at `all` labels on VSMEC** (4× training lifts `random@all` from `0.397` to `0.471`, `+0.074`), directly contradicting `docs/PROGRESS.md` L101 (*"the tuned short schedule was not starving the baseline"*).
- **Evidence (`audit_all.py` §5G, seeds 0–4 vs frozen CSV):**
  - `dbpedia14` b=64: LR `C=1.0` = **0.687** vs frozen `C=10000` = **0.595** (`+0.092`).
  - `vsfc_topic` b=64 / 256: LR `C=1.0` = **0.313 / 0.568** vs frozen = **0.264 / 0.491** (`+0.049 / +0.077`).
  - `vihsd` b=64: LR `C=1.0` = **0.304** vs frozen = **0.242** (`+0.062`).
  - `banking77` b=64 / 256: LR `C=1.0` = **0.207 / 0.439** vs frozen = **0.163 / 0.415** (`+0.044 / +0.024`).
  - Note: Even against `C = 1.0` LR, `written` still wins comfortably on T5/T5b (e.g. Banking77@256 `0.653` vs `0.439`, DBpedia@256 `0.898` vs `0.862`, VSFC@256 `0.654` vs `0.568`), and T4/T4b rescued the random-MLP comparison.
- **Fix / wording change:** Delete the claim that English-SMS tuning *"favours the baseline"* and delete/revise `PROGRESS.md` L101 to note VSMEC's +0.074 jump at `all`. Present frozen `en_sms` hyperparameters accurately as a *zero-eval-tuning discipline* that turned out to under-train random MLPs (addressed by T4/T4b) and under-regularize TF-IDF+LR on multi-class sets (narrowing, but not reversing, T5/T5b).

#### H4. `longtrain_ext.py` uses frozen `T90 = 0.357` on VSMEC even though 4× `random@all` jumps to `0.471`, masking a collapse of the `305×` / `84×` ratio
- **Claim / files:** `scripts/longtrain_ext.py` L36–37; `reports/longtrain_ext.md` L8, L28–31; `reports/economics.md` L32; `docs/PROGRESS.md` L159, L168.
- **What is wrong:** Because 4× training lifts VSMEC `random@all` from `0.397` to `0.471` (+0.074), keeping the frozen target `T90 = 0.357` sets the bar at only **75.8%** of 4× full-data F1. Under a self-consistent 4× target `T90_4x = 0.9 × 0.471 = 0.4241`:
  - `written` (B) reaches only `0.414` at 1,024 labels and never crosses below `all`.
  - `written_pseudo` (B+C) reaches `0.4238` at 512 and crosses at **1,024 labels** (`0.4285`), raising B+C's cost from `$0.73` to **`$41.69`** (57× higher!).
  - Consequently VSMEC's 4× cost ratio drops from `305×` (vs `all`) and `84×` (T1's mixed 4×-A / frozen-B+C ratio) to **`~5.3×`** vs `all` (`$221.92 / $41.69`), and likely `~1.5–2×` if A's crossing against `0.424` lies near 2,048–3,072 (`reports/prospective.md` L34 shows 4× A reaches `0.399` at 2,048 and `0.449` at 3,072 → `$122.88 / $41.69 = 2.95×`!).
- **Evidence:** `audit_all.py` §5B and `audit_final_tiny.py` §2a (`VSMEC 4x: random@all=0.47123, T90_4x=0.42411, B@1024=0.41436, B+C@512=0.42381, B+C@1024=0.42848`). On the other four extension datasets (`vsfc_topic`, `vihsd`, `banking77`, `dbpedia14`), self-consistent 4× T90 leaves crossings virtually unchanged (ViHSD B+C improves slightly from `all` to `1024`).
- **Fix / wording change:** Logged in `docs/PREREG.md` extension change log. In the report, do not quote `305×` or `84×` for VSMEC without reporting the self-consistent 4× crossing (`~3.0×` at A = 3,072 vs B+C = 1,024).

#### H5. T12's shuffled teacher actively poisons BERT (`S < E`), so it does not control for benign unlabelled-text exposure; `PROGRESS.md` misstates `S − E` on 2 datasets
- **Claim / files:** `docs/PREREG.md` L255–267; `docs/PROGRESS.md` L185, L198; `reports/prospective.md` L382–416.
- **What is wrong:**
  1. **Active corruption vs exposure:** On the 4,000-text unlabelled pool (seed 0), the shuffled teacher outputs **confident wrong or class-collapsed soft targets** (`vi_sms` 97.6% one class, `max_p = 0.87`; `vsfc_topic` 92.3% one class, `max_p = 0.84`; `ag_news` `poolF1 = 0.188`, `max_p = 0.68`; `dbpedia14` `poolF1 = 0.070`, `max_p = 0.55`). Training BERT for 250 steps to fit confident wrong labels **actively hurts** `S` relative to plain `E` on 5 of 9 datasets (`vi_ocd` −0.066/−0.069, `sst2` −0.073, `ag_news` −0.072/−0.036, `vsmec` −0.022, `dbpedia14` −0.035). Thus T12 rules out *"any sparse teacher / 250 arbitrary soft-target steps"*, **not** *"benign unsupervised domain adaptation (e.g. 250 steps of MLM on 4,000 in-domain texts)"*.
  2. **Factual error in `PROGRESS.md` L185:** Claims *"With labels it is no better than plain BERT (S − E ≈ 0 or negative)"*. In fact, `S` significantly **beats** `E` at 16 labels on `vsfc_topic` (`+0.048 [+0.006, +0.090]`) and `vihsd` (`+0.025 [+0.012, +0.041]`) — likely because unshuffled output biases `b2` transfer those datasets' strong class-frequency priors (71.5% lecturer, 82.7% clean).
- **Evidence:** `audit_all.py` §5E; `reports/prospective.md` L401, L407.
- **Fix / wording change:** Logged in `docs/PREREG.md` T12 section. In the report, state accurately that T12 shows *distillation needs the written word-to-class mapping rather than arbitrary soft targets*, acknowledge that `S` hurts `E` on 5 panels and helps `E` on 2 imbalanced Vietnamese panels (`vsfc_topic@16`, `vihsd@16`), and note that an unsupervised MLM-on-4,000-texts control was not run.

#### H6. Pre-registration integrity: combined commits, non-confirmatory RQ1/RQ3, and P2 pooling seen + unseen datasets
- **Claim / files:** `docs/PREREG.md`; `docs/PROGRESS.md` L131, L164; `reports/extension.md` L9; git history `41661ce`…`7477674`.
- **What is wrong:**
  1. **Commit timing:** Every `PREREG.md` section was committed in the **exact same commit** as its `results/*.csv` (`dcf436e`, `438d7c1`, `c71dbfb`, `35c3167`, `de1e566`, `7477674`). On the positive side, `git log -p -- docs/PREREG.md` confirms **strictly append-only history** (zero deleted or altered lines once committed). Still, git cannot prove pre-run timing — only the omp session transcripts can.
  2. **RQ1/RQ3 (`results/main.csv`) predates `PREREG.md`:** `main.csv` was committed in `41661ce` under `PLAN.md`, before `PREREG.md` existed (`dcf436e`), and without pre-registered pass/fail rules or the T90 target. It should be presented as **plan-guided primary analysis**, not formally pre-registered confirmatory testing.
  3. **P2 mixes 4 already-seen datasets with 5 unseen ones:** `reports/extension.md` reports `ρ = +0.91, p = 0.001 (n = 9)`, pooling the 4 original datasets (which already showed `C = 2, 2, 2, 4` → gains `+0.09, +0.16, +0.17, +0.43` and inspired P2!) with the 5 new datasets. On **only the 5 unseen extension datasets**, Spearman ρ is **`+0.80` (`p = 0.104`, n.s.)**, and the relationship is non-monotonic (`dbpedia14` C=14 `+0.731` > `banking77` C=77 `+0.576`; `vsfc_topic` C=4 `+0.338` > `vsmec` C=7 `+0.284`).
  4. **Post-hoc labelling check & T10–T13 thresholds:** The known post-hoc items (T90 target, T1 cost ratios, B+C headline on original 6, error analysis, exploratory fusion correlation `−0.456` and averages `0.696/0.672/0.600/0.704` — all verified exact!) are properly labelled in `PREREG.md`/`PROGRESS.md`. Team-designed T10–T13 use a uniform majority rule (`≥5/9`) rather than tuned thresholds, and T10a/b/c failed transparently, **but** they reuse the same 9 datasets after T9 and should be called *prospective follow-ups* rather than independent out-of-sample replications.
- **Evidence:** `git log --name-status -- docs/PREREG.md results/`; `git log -p -- docs/PREREG.md`; `audit_final_tiny.py` §3.
- **Fix / wording change:** State explicitly in Methods that `PREREG.md` was written pre-run inside the working session and committed alongside each phase's outputs (append-only after commit), frame RQ1/RQ3 as plan-guided primary experiments, and report P2's unseen-only correlation (`ρ = +0.80, p = 0.104, n = 5`) alongside the pooled `n = 9` value.

---

### Medium

#### M1. `error_analysis.py:wrong_sign` ignores ReLU, inflating VI SMS wrong-sign counts and `<url>` push by 2.7×
- **Claim / files:** `scripts/error_analysis.py` L81; `reports/error_analysis.md` L48–63; `docs/PROGRESS.md` L209.
- **What is wrong:** `wrong_sign` computes `(w.W2[1] - w.W2[0]) @ w.W1`, ignoring `ReLU(b1 + W1 x)`. In Astra's VI SMS writes, hidden biases are negative (`−0.3` to `−1.0`) and `<url>` carries negative weights inside ham units (e.g., `writes/vi_sms/astra_1.json` unit 0 `"OTP issuance"`: `bias = -0.45`, `"<url>": -1.6`). At `x = e_<url>`, `ReLU(-0.45 - 1.6) = ReLU(-0.45) = 0`, so that unit's exact contribution is `0.00`, yet the linearisation counts `(-0.68 - 0.68) * (-1.6) = +2.18` phantom spam push.
- **Evidence (`audit_all.py` §5F & `audit_final_tiny.py` §5):**
  - On `vi_sms`, exact single-term ReLU push `f(e_t) − f(0)` reduces terms wrong in ≥3 writes from **30 to 20**, lowers every single top-8 term's wrong-write count (`truy cap` 6→4, `tai khoan` 6→3, `truy cập` 6→4, `lh <number>` 6→3, `xac` 6→3, `tham gia` 6→3, `lh` 5→3, `tại <url>` 5→4), and reduces `<url>` from **6/6 writes, median +4.35** to **5/6 writes (`astra_3` = 0.00), median +1.63**.
  - On `vi_ocd` (6 terms) and `sst2` (0 terms), exact and linearised sets match.
  - Also `docs/PROGRESS.md` L209 cites accented **`tài khoản`** (`188 ham / 60 spam`, log-odds −0.12, not wrong-sign) instead of the table's unaccented **`tai khoan`** (`259 ham / 32 spam`).
- **Fix / wording change:** Update `scripts/error_analysis.py:wrong_sign` (or note in the report) to use exact single-term ReLU differences `f(e_t) − f(0)` (same formula as T6) or average marginal flip over training texts, and fix `tài khoản` → `tai khoan` in the text.

#### M2. `economics.py:direct()` omits `labels=range(C)`, creating an undocumented +0.034 discrepancy on Banking77; break-even claim omits Banking77
- **Claim / files:** `scripts/economics.py` L77; `reports/economics.md` L234; `docs/PROGRESS.md` L116, L160.
- **What is wrong:** On Banking77's 200-text direct sample, only **74 of 77** classes appear in `y_true ∪ y_pred`. `economics.py` L77 calls `f1_score(..., average="macro")` without `labels=list(range(C)), zero_division=0` (violating `PREREG.md` L141), yielding `0.8683` instead of `0.8344` (`+0.034`). (Averaging over present classes is statistically sensible for an unstratified 200-text sample of 77 classes, where missing 3 classes is sample sparsity rather than classifier error — the flaw is silently deviating from the stated all-class macro-F1 rule and comparing a 74-class 200-text score directly against a 77-class 3,080-text BoW score `0.882`.) Also `PROGRESS.md` L116 states *"The pre-registered break-even (B within 0.02 of D) never triggers"*, ignoring that Banking77 **does** trigger it (`421,096` messages at B = `all` labels, `$400.78`).
- **Evidence:** `audit_all.py` §5A (`default=0.8683` vs `labels=range(77)=0.8344`, 74/77 classes present); `reports/economics.md` L234.
- **Fix / wording change:** Logged in `docs/PREREG.md` Part 1 change log. Disclose in the report that Banking77's 200-text D score averages over the 74 present classes (`0.868`; `0.834` over all 77) and note that Banking77 is the sole dataset triggering the break-even rule (at 421k messages, requiring all 10k labels).

#### M3. Undisclosed ViHSD leakage (12.0% exact duplicates, 205 conflicting labels) and concrete evidence of dataset recognition / corpus fingerprinting (RQ4)
- **Claim / files:** `reports/data_cards/vihsd.md`; `docs/PROGRESS.md` L25–56, L84; `docs/HANDOFF.md` §5.3; `keywords/banking77/*.json`, `writes/dbpedia14/*.json`.
- **What is wrong:**
  1. **ViHSD leakage omitted from summaries:** `reports/data_cards/vihsd.md` records **802 of 6,680 test rows (12.0%)** with an exact duplicate in train, **878 (13.1%)** with a near duplicate, and **205 distinct exact texts with conflicting labels** — worse leakage than VI SMS (7.9%) and ViOCD (7.7%), plus substantial label noise — yet it is absent from `PROGRESS.md` Dataset findings and `HANDOFF.md` §5.3.
  2. **Concrete RQ4 memorisation / recognition evidence:** Even without dataset names in prompts, LLMs directly identified famous benchmarks:
     - Banking77's exact 77 class names (including `Refund_not_showing_up` and `reverted_card_payment?`) caused Astra's keyword agents (`astra_1`, `astra_3`, `astra_4`, plus an accepted write) to literally output **`"revolut"`** (`"to my revolut"`, `"leave revolut"`), naming the benchmark's underlying company.
     - DBpedia-14's 2,000-term vocabulary contained distinctive Wikipedia-dump tokens (`gmina`, `voivodeship`, `masovian voivodeship`, `province iran`, `romanized as`, `arctiidae`, `marine gastropod`, `wingspan`, `uss`, `hms`) that the writers mapped directly to `village`, `animal`, and `mean_of_transportation`.
- **Evidence:** `reports/data_cards/vihsd.md` L24–29; `audit_extra.py` §B; `task-105` (`revolut_kw=1` in accepted Banking77 keywords); `keywords/banking77/astra_{1,3,4}.json`; `writes/dbpedia14/opus_2.json`.
- **Fix / wording change:** Include ViHSD's 12.0% train–test duplication and 205 label-conflict keys in the Dataset (20%) section. In RQ4, cite the `"revolut"` keyword and DBpedia Wikipedia-boilerplate terms as direct evidence that hiding the dataset name does not prevent dataset recognition when class names or corpus vocabularies are distinctive — reinforcing why the prospective fresh SMS / post-registration news sets are essential.

#### M4. Overstated causal or descriptive claims in `docs/PROGRESS.md` (untested causes without `[likely / not tested]` and table mismatches)
- **Claim / files:** `docs/PROGRESS.md` L74, L82, L147, L177, L206; `docs/HANDOFF.md` §5.3, §5.5.
- **What is wrong:**
  1. **L74 (`sign_only`):** *"Magnitudes barely matter. The sign-only start is within about 0.01 of the full written start almost everywhere."* Overstated: `sign_only` trails `written` by **0.022–0.065** on 5 of 9 datasets (`vi_sms/heldout_batch` −0.059 at 0 / −0.047 at 8 / −0.065 at all; `banking77` −0.049 at 0 & 8; `vi_sms/dedup_grouped` −0.046 at 0; `vihsd` −0.027 at 0 / −0.044 at 256; `ag_news` −0.032 at 0; `vsmec` −0.022 at 0), and `sign_only` leaves `b1`, `W2`, and `b2` magnitudes untouched (`src/warmdraft/writer/__init__.py` L173–177).
  2. **L206 (Error analysis):** *"Coverage explains distillation."* Stated as a causal fact without `[likely / not tested]` and contradicted by `reports/error_analysis.md` L36–44: on `dbpedia14` (only **1%** uncovered), `ag_news` (5% uncovered), `vi_sms` (4% uncovered — where `D@0` is actually **worse** on uncovered texts, 0.52 vs 0.64!), and `sst2` (14% uncovered), `D@0` gains **+0.07 to +0.10 accuracy on COVERED texts** (86–99% of the dataset). Also on `vihsd` (42% uncovered), W@0 achieves **0.92** on uncovered texts (majority `clean`), not "near chance".
  3. **L82 (Writers):** *"Astra is ahead on the Vietnamese sets"* holds on 3 of 5 (`vi_ocd`, `vi_sms`, `vsfc_topic`), whereas Opus is slightly ahead at 0 labels on `vihsd` (`0.535` vs `0.529`) and `vsmec` (`0.401` vs `0.397`).
  4. **L147 (Shuffled control):** Lists only ViHSD and VSMEC for positive shuffled gains, omitting `vsfc_topic` (`+0.020` to `+0.029` at 16–64) and `sst2` (`+0.033` at 16).
  5. **L177 (T8 secondary):** Notes 6-write ensembling helps on 7/9 at 64 labels, omitting that it significantly *hurts* on `vsfc_topic` (`−0.008 [−0.012, −0.005]`).
  6. **Banking77 encoder under-training (`HANDOFF.md` §5.3):** At `b = 16`, only 16 of 77 classes appear in `idx` (hard macro-F1 ceiling `16/77 = 0.208`); 200–250 steps at `lr = 2e-5` severely under-trains a fresh 77-class head for both `E` (0.033/0.124/0.327) and `D@0` (0.174), and fine-tuning `D@0` for 200 hard-label steps on 16 classes causes catastrophic forgetting (`D@16 = 0.062`).
- **Evidence:** `reports/main.md`, `reports/main_ext.md`, `reports/error_analysis.md`, `reports/prospective.md`, `audit_all.py` §6.
- **Fix / wording change:** Revise each sentence per above; replace *"Coverage explains distillation"* with *"Both contextual generalisation on covered texts (+0.07–0.10) and recovery on uncovered texts contribute to D@0's gains [descriptive; causal share not isolated]"*; explicitly explain Banking77's 16/77 unseen-class ceiling and 77-class head under-training/forgetting.

#### M5. Clean-clone reproducibility and process-record audit gaps (`runs/proba/`, T13 transcripts & costs)
- **Claim / files:** `.gitignore` L6; `scripts/prospective.py` L322; `scripts/error_analysis.py` L20; `scripts/collect_keywords.sh` L27; `scripts/collect_llm_batches.sh` L22; `results/llm_costs.csv`.
- **What is wrong:**
  1. `runs/` is git-ignored, so `scripts/prospective.py` (T8 needs `runs/proba/p3_ens*`) and `scripts/error_analysis.py` (needs `runs/proba/hybrid` and `distill`) **crash on a clean git clone** until those grids are rerun (especially T10/T11, which require ~7.3 GPU hours).
  2. **Process records verified:** All 58 write JSONs (54 `ok`, 4 `rejected`: 2 SST-2 Opus, 1 DBpedia Opus, 1 Banking77 Astra) carry `"note": "transcript: N tool call(s)"` and match `results/llm_costs.csv` (58/58). All 56 `llm/*/*.json` batches are `ok`, end in `S`, and appear in `results/llm_costs.csv` with 0 discarded non-S agents present. **Gaps:** Neither `keywords/*/*.json` (54 `ok`, 3 `rejected` Banking77 Astra) nor `llm/*/*.json` persist the transcript tool-call count (the shell scripts checked `history://...` transiently without saving a `note`), and **0 of 57 T13 keyword agents appear in `results/llm_costs.csv`** (so T13's dollar cost vs weight-writing is unrecorded).
- **Evidence:** `audit_all.py` §3; `.gitignore`.
- **Fix / wording change:** Document in `README.md` that `prospective.py` (T8) and `error_analysis.py` require `runs/proba/` (or add a `--skip-proba` flag to `prospective.py` so T1–T7 and T9–T13 reproduce from committed CSVs alone). Note in the report that T13 keyword-agent dollar costs were not logged and that `history://` transcript checks for T13/labelling were verified at collection time but not persisted inside the JSON files.

---

### Low

#### L1. Minor engineering quirks (verified, no verdict flips)
- **Hybrid `W` vs `main.csv` (`0.001116` diff):** Exactly 161 of 162 rows match `0.000000`; the lone mismatch (`sst2`, b=256, seed=0, `astra_1`: `0.685117` vs `0.686233`) was reproduced directly (`audit_final_tiny.py` §1) and traced to `scripts/hybrid.py` not calling `runner.single_thread()` (1 test prediction out of 872 flips under multi-threaded CPU BLAS). `distill.csv` W@0 matches `main`/`main_ext` W@0 to `0.000000` (54/54); `main_ext` vs `dense_ext` overlap matches `0.000000` (1,050/1,050).
- **Float16 probability quantization (`experiment.py` L172, `hybrid.py` L71, `distill.py` L65):** Saving probabilities as `float16` shifts argmax F1 by up to `0.00115` (`T8` `p3_ens_random` npz vs float32 CSV max `|Δ| = 0.001148`; `T11c` `vi_ocd` `0.0329` vs `0.0323`). Does not change any verdict.
- **Undocumented gradient clipping in T9–T12:** `scripts/encoders.py` L94 applies `clip_grad_norm_(model.parameters(), 1.0)` (omitted from `PREREG.md` L189–192) and calls `sched.step()` unconditionally after `scaler.step(opt)`.
- **Silent LLM off-by-one output-layer error in an accepted write:** `writes/sst2/opus_3.json` shifts output weights on hidden units 11–15 by one slot (`"artistic quality"` gets `+1.8` toward `negative`, `"failure words"` gets `+1.0` toward `positive`, `"generic quality words"` gets `0.0`), passing JSON schema validation and dropping `opus_3` to `0.670` (vs `opus_4 = 0.711`, `opus_5 = 0.707`). Worth highlighting in the report as a genuine qualitative failure mode of LLM weight-writing.
- **`model.py` minibatch drop-last:** `pos + cfg.batch_size > n` drops the remainder `n % 256` before reshuffling each epoch (benign stochastic sampling).

#### L2. Stale / imprecise documentation and demo scope vs `PLAN.md`
- `docs/PROGRESS.md`: L3 still says `"no GPU was needed so far"` (after ~10 GPU hours of T9–T12); L10 says `"5 datasets"` (now 10); L19 formula `"5 × 6 × 9 × 10 × 6 = 13,140"` is imprecise shorthand (product = 16,200; actual 13,140 is exact because `random` has 1 run and `frozen_head` skips budget 0); L164 says `"T10–T11 were added by the team"` (should be `T10–T13`).
- `docs/PREREG.md` L1 is dated `2026-11-21`, though commit `dcf436e` is `2026-11-20 23:53:33 +0700` (7 minutes before midnight local time).
- `scripts/prospective.py` L1 docstring says `T1-T10` (implements `T1-T13`); `PREREG.md` L154 says T4 written comes from `main_ext` (budget `1024` actually comes from `dense_ext`, verified identical `0.000000` on overlapping budgets).
- `app/demo.py` implements single-model prediction + fired units (matching `README.md`), omitting the side-by-side random/written/shuffled view and weight-survival diff described in `PLAN.md` L153–156. Either update the demo or align the report description to what `app/demo.py` actually does.

---

## 2. Checks that passed cleanly (confirmed correct)

- **Bit-for-bit report reproduction:** `scripts/prospective.py` and `scripts/error_analysis.py` produced zero `git diff` against committed `reports/prospective.md` and `reports/error_analysis.md`.
- **Zero train/test/vocab leakage in code:** For all 12 `(dataset, scheme)` pairs, `data.load` matches cached `runner.prepare` (`ids_train`, `ids_test`, `y_train`, `y_test`) identically; `shared_pool` has `0` ID overlap with every split's test set; all 9 `writes/*/prompt.md` and `keywords/*/prompt.md` match `render_prompt` byte-for-byte; no dataset name appears in `Spec.description`.
- **Nested label sampling:** `budgets.nested_order` produces exact permutations shared across every arm and model (`experiment.py`, `baselines.py`, `encoders.py`, `hybrid.py`, `distill.py`).
- **Shuffled control (`writer.shuffled`):** Clean 9–10 frequency-bin permutations across all 9 datasets (`bin_sizes` 102–356; only 0–3 of 122–706 non-zero columns stay in place by chance).
- **Hybrid `R` zero-init & soft-target distillation:** `getattr(model.classifier, "out_proj", model.classifier)` correctly zeroes `classifier` on DistilBERT and `classifier.out_proj` on PhoBERT/RoBERTa; `encoders.finetune` passes float probability targets cleanly to `F.cross_entropy`; `distill.py` copies GPU `state_dict` off-device via `.cpu()` without aliasing.
- **T10 reproducibility & exploratory fusion numbers:** `E` matches `encoders.csv` within `0.0057` (mean `0.0000`); `W` matches `main`/`main_ext` exactly on 161/162 rows; exploratory fusion means (`F = 0.6959`, `W = 0.6724`, `E = 0.5998`, hindsight `0.7042`) and `Spearman(|W−E|, F − max(W,E)) = −0.4560 (p = 0.0168)` match `PROGRESS.md` L199 exactly.
- **All CSV row counts & T1/D4/LLM-unit-cost arithmetic in `PROGRESS.md`:** Verified exact (`main` 13,140; `dense` 17,460; `main_ext` 10,950; `dense_ext` 14,550; `dynamics+ext` 3,080; `longtrain_ext` 2,625; D4 jitter higher at `all` on 10/11 panels; T1 post-hoc cost ratios 9.24× AG News, 2.97× SST-2, 82.02× VSFC, 84.43× VSMEC; VI SMS heldout_batch C@0 0.9065 vs A@1024 0.9167; `vi_sms` dedup/heldout_batch splits have 0 exact and 0 near cross-split duplicates).
- **Known weaknesses (§6 of `HANDOFF.md`):** All 6 admitted weaknesses are genuinely documented in `PROGRESS.md`/`PREREG.md` (with the caveats noted in H3, H4, C2, and M4).

---

## 3. Reproduction log

All read-only audit scripts are preserved in the conversation scratch directory (`C:/Users/bean/.gemini/antigravity-cli/brain/84f1f7e6-6f90-4a0f-9b24-531a7ee423a8/scratch/`).

| Check | Command | Key output |
|---|---|---|
| Regenerate Part-3 verdicts & error analysis | `uv run python scripts/prospective.py; pushd scripts; uv run python error_analysis.py; popd; git diff --stat` | Exit 0; 13 PASS / 6 FAIL (`T1–T5b, T7, T11a–c, T12, T13` PASS; `T6, T8, T9, T10a–c` FAIL); **`git diff --stat` completely empty** (bit-for-bit match). |
| PREREG git history & append-only audit | `git log --name-status -- docs/PREREG.md results/` and `git log -p -- docs/PREREG.md \| Select-String "^(commit \|---\|\+\+\+\|@@\|-[^-])"` | 6 commits (`dcf436e`..`7477674`), each committing `PREREG.md` alongside its `results/*.csv`; **0 deleted/modified lines** in `PREREG.md` across all history. |
| Alignment, leakage, Rule S, shuffled bins, process records, small-sample stats, hotspots, PROGRESS verification | `uv run python .../scratch/audit_all.py` | All 12 splits OK (`id_overlap=0`); Rule S `k<2` triggers 100% on all 5 extension datasets; 54 ok / 4 rej writes (58/58 in `llm_costs.csv`), 54 ok / 3 rej keywords (0/57 in `llm_costs.csv`), 56/56 `S` llm batches ok; T11b@16 `4/9` t-CI (`3/9` Holm); T13 `4/9` paired-t & Welch; T9@16 `5/9` t-CI; Banking77 direct `0.8683` (74 cls) vs `0.8344` (77 cls); VSMEC 4× `T90_4x=0.424` → B `all`, B+C `1024`; W in-sample CE `0.013–0.228`; S pool `topCls=97.6%` VI SMS / `92.3%` VSFC / `poolF1=0.070` DBpedia; `vi_sms` `<url>` exact push median `+1.63` (5/6) vs lin `+4.35` (6/6); LR `C=1` beats frozen `C=10000` by `+0.044` to `+0.092` on multi-class tasks. |
| T13 tokenization, contractions, vocab fingerprinting, PR-AUC/recall@5%FPR | `uv run python .../scratch/audit_extra.py` & `audit_prauc.py` | Banking77 K: 243 dead contractions, 85 dropped >3-token keywords, 1 `"revolut"` keyword; fixing contractions adds `+0.0067` (Banking77) and `+0.0029` (SST-2); `vi_sms/official` `written − random` PR-AUC `−0.065..−0.055`, `recall@5%FPR` `−0.064..−0.066`; `vi_sms/heldout_batch` PR-AUC `−0.070` (8), `−0.149` (16); `sst2/opus_3` unit 15 all-zero output weights (off-by-one units 11–15). |
| Threading diff, P2 unseen-only, float16 diff, exact counts | `uv run python .../scratch/audit_final_tiny.py` | `sst2 b=256 s=0 astra_1`: multi-thread `0.685117` (`hybrid.csv`) vs 1-thread `0.686233` (`main.csv`); `main_ext` vs `dense_ext` overlap `0.000000`; P2 unseen-5 `ρ = +0.80, p = 0.104`; T8 float16 max `|Δ| = 0.001148`; `vi_sms` `tai khoan` 259/32 vs `tài khoản` 188/60. |
| Test-set bootstrap CIs for T11c and T11b@64 | `uv run python .../scratch/audit_testboot.py` | `vi_ocd` T11c 6-seed mean `+0.0329`, test-boot CI `[+0.0172, +0.0483]` (width `0.031` vs seed CI width `0.009`); all 5 passing T11c and T11b@64 datasets remain > 0 under test-set bootstrap alone, confirming test variance is material on small test sets (`n < 900`). |

---

## 4. Corrections appended to `docs/PREREG.md` change logs

No existing rule text or historical entry in `docs/PREREG.md` was modified. Dated `2026-11-21 (independent review)` entries were appended to the relevant change-log sections documenting:
- Part 1 change log: Rule S `k < 2` fallback bug on all 5 extension datasets; Banking77 `direct()` 74/77-class inconsistency; header date off-by-7-minutes (`2026-11-21` vs commit `2026-11-20 23:53 +0700`).
- Extension change log: VSMEC self-consistent 4× `T90 = 0.424` crossing shift (`305×`/`84×` → `~3–5×`); P2 unseen-5 correlation (`ρ = +0.80, p = 0.104`); ViHSD 12.0% exact duplicates and 205 label conflicts.
- T9, T10, T11, T12, T13 post-run logs: small-sample paired t-CI / Holm-Bonferroni / Welch sensitivity (T9@16 `5/9`, T11b@16 `4/9` [Holm `3/9`], T13 `4/9`); T10b in-sample stacking starvation and multi-thread `0.0011` W diff; T12 poisoned-teacher asymmetry and positive `S − E` on `vsfc_topic@16`/`vihsd@16`; T13 vocabulary-access asymmetry, contraction prompt mismatch, and unlogged costs/transcript notes.

---

## 5. Verdict table for headline claims (`docs/HANDOFF.md` §2)

| Headline claim (§2) | Verdict | Basis & required qualification |
|---|---|---|
| 1a. *"At 8 labels it beats random on all 11 panels: +0.08 (VI SMS) to +0.73 (DBpedia)."* | **Overstated** | **Supported for macro-F1 only.** Reversed on co-primary `PR-AUC` (`−0.065` official, `−0.070` held-out) and secondary `recall@5%FPR` (`−0.064`, `−0.076`) on VI SMS. State metric scope explicitly; cite T4/T4b showing the macro-F1 gain survives tuning on E5. |
| 1b. *"The gain grows with the number of classes (ρ = 0.91)."* | **Overstated** | Pools 4 already-seen datasets with 5 unseen ones; on the 5 unseen datasets alone `ρ = +0.80 (p = 0.104, n.s.)` and is non-monotonic (`dbpedia14` > `banking77`, `vsfc_topic` > `vsmec`). Report both `n = 9` and unseen `n = 5`. |
| 2a. *"The shuffled-words control loses the gain, and the signs-only start keeps it."* | **Overstated** | Shuffled control is **Supported** (with minor `+0.01–0.04` bias retention on 4 datasets). Sign-only is **Overstated**: drops `0.022–0.065` on 5/9 datasets (not "within ~0.01 almost everywhere") and only binarizes `W1`, leaving `W2`/`b1`/`b2` exact. |
| 2b. *"It beats a class-name start (T2) and LLM keyword rules (T13)."* | **T2: Supported / T13: Overstated** | T2 passes decisively (`+0.32–0.52` at 8 labels). T13 is fragile: drops from `6/9` to **`4/9` (FAIL)** under paired t-CI and unpaired Welch t-test, and gives `W@0` the 2,000-term corpus vocabulary while giving `K` none (plus a contraction prompt bug). |
| 2c. *"At zero labels, though, it behaves like a weighted keyword list (T6 failed)."* | **Supported** | Pooled gain `+0.0115 < 0.015`; near-zero on DBpedia/VSFC/VSMEC (`+0.0016–0.0025`), modest ReLU non-additivity only on Banking77 (`+0.0334`) and ViHSD (`+0.0182`). |
| 3a. *"Pretrained encoders win from about 64 labels (T9 failed). Combining outputs does not beat both (T10 failed)."* | **Supported (with caveats)** | T9 fails even at 16 labels under t-CI (`5/9`, not `7/9`). T10a/c failures are solid; T10b (residual R) failed due to an in-sample stacking bug (`W` CE `0.013–0.228` on `idx`), so OOF/`W@0` residual fine-tuning remains untested. |
| 3b. *"Distilling the written model into BERT does [beat both] (T11 passed), and the gain needs the written knowledge (T12 passed)."* | **Overstated** | **T11a** (`D > E`, 7–8/9) and **T11c** (`D@0 > W@0`, 5/9, exact threshold) are **Supported** (with Banking77 failure `−0.42` noted). **T11b** (`D > both W and E`) is **Overstated** — drops to **`4/9` at 16 (FAIL)** under paired t-CI and **`3/9` (FAIL)** under Holm-Bonferroni. **T12** rules out arbitrary soft-target steps, not benign unlabelled-text exposure (MLM), because `S` actively poisons BERT (`S < E` on 5 panels). |
| Economics (phase 1 & P4): *"Cost ratios after T1 (~3×–84×) and 4× check (DBpedia 18×, VSFC 610×, VSMEC 305×)."* | **Overstated (on VSMEC)** | AG News (~9×), SST-2 (~3×), DBpedia (18×), and VSFC (~82× under T1) hold directionally (with C alone beating B+C on original VI sets). On **VSMEC**, a self-consistent 4× `T90 = 0.424` collapses the ratio from `305×`/`84×` to **`~3–5×`**. Rule S broke (`0% written`) on all 5 extension datasets. |
