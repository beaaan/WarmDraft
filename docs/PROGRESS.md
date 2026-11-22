# Progress: 22 Nov 2026

The Nov 20–22 setup is done, and so are the Nov 23–27 pilot, the 54 LLM writes, the full main grids, the cost-matched comparison, the five-dataset extension, Part 3 prospective tests (T1–T13), and Part 4 review-driven confirmatory & diagnostic follow-ups (T5c, T10b-R0, T11-ext, T11-B77, T12b, T14–T16, Rule S2). Everything ran locally: bag-of-words grids on CPU (capped at 4 workers), and encoder / hybrid / distillation / MLM grids (~18 GPU hours total across Parts 3–4) on the RTX 3060 Laptop GPU. An independent pre-report review (`docs/REVIEW.md`) audited all claims, code, and statistics on Nov 21; its corrections and Part 4 follow-up resolutions are incorporated below.

## Done

| Plan item | Status | Where |
|---|---|---|
| Environment (`uv`, Python 3.12, torch 2.14.1+cu130; CUDA sees the RTX 3060 Laptop) | ✅ | `pyproject.toml`, `uv.lock` |
| Loaders for 10 datasets (9 eval + 1 tune), pinned to Hugging Face commits | ✅ | `src/warmdraft/data.py` |
| VI SMS audit: leakage, template groups, batches, surface cues, within-class batch probe | ✅ | `reports/data_cards/vi_sms_audit.md` |
| Three VI SMS splits (official / dedup_grouped / heldout_batch) | ✅ | `data/splits/vi_sms/` |
| Short data cards for all 10 datasets | ✅ | `reports/data_cards/` |
| Tuning on English SMS Spam only, then frozen | ✅ | `configs/frozen.json`, `reports/tuning/` |
| TF-IDF + LR / NB baselines on all 6 original splits (9 budgets × 10 seeds) + E5 | ✅ | `reports/baselines.md`, `reports/p3_baselines_ext.md` |
| Writer prompt, JSON schema, parser, control arms | ✅ | `src/warmdraft/writer/` |
| 54 accepted writes (4 rejected kept with reason): Opus 5.5 & GPT-6.2-Astra × 3 × 9 datasets | ✅ | `writes/` |
| Pilot (VI SMS) | ✅ | `reports/pilot_vi_sms.md` |
| Main grid (original 6 splits): 5 arms × 6 splits × 9 budgets × 10 seeds (random 1 run, written arms 6 writes, frozen_head skips b=0) = 13,140 runs | ✅ | `results/main.csv`, `reports/main.md`, `reports/secondary_metrics.md` |
| Figure, label-savings table, comparison with classic baselines, per-writer table | ✅ | `reports/analysis.md`, `reports/figures/learning_curves.png` |
| Annotation guideline for the fresh SMS set | ✅ | `docs/annotation_guideline.md` |
| Cost-matched comparison (A/B/C/B+C/S/D), pre-registered | ✅ | `docs/PREREG.md`, `reports/economics.md` |
| Extension, pre-registered: 5 harder datasets, 30 writes, 30 labelling/direct runs; main grid (10,950 runs), dense cost grid (14,550), dynamics trace (3,080), 4× check (2,625) | ✅ | `reports/extension.md`, `reports/dynamics.md`, `reports/longtrain_ext.md` |
| Part 3 prospective tests T1–T13 (reviewers + team), error analysis, Gradio demo, independent review | ✅ | `reports/prospective.md`, `reports/error_analysis.md`, `app/demo.py`, `docs/REVIEW.md` |
| Part 4 confirmatory & diagnostic follow-ups (T5c, T10b-R0, T11-ext, T11-B77, T12b, T14–T16, Rule S2) + turnkey fresh/T13-v2 scripts | ✅ | `reports/part4.md`, `results/p4_*.csv`, `reports/figures/p4_*.png`, `scripts/{eval_fresh,keyword_rules_v2}.py` |

## Dataset findings (for the Dataset 20% section)

**VI SMS, official split:**
- 47 of 597 test rows (7.9%) appear verbatim in train, covering 27 distinct messages.
- 101 test rows (16.9%) have a near duplicate in train (Jaccard ≥ 0.85).

**VI SMS, `date` column:**
- It marks collection batches and has only 21 values.
- The batches are close to a single class each: Aug 3 has 627 ham and 0 spam; Jul 22 and Jul 24 together have 1 ham and 528 spam.

**Batch probe, run within one class.** TF-IDF + LR predicts the collection batch from the text:

| Probe | AUC | Permutation null AUC | p |
|---|---|---|---|
| Ham only | 0.93 | 0.50 | 0.005 |
| Spam only | 0.92 | 0.50 | 0.005 |

So the batches differ in source or style, and part of what a classifier learns on this data can be batch identity rather than scam content.

**Surface cues:**

| Cue | Ham | Spam |
|---|---|---|
| `[TB]` tag | 432 | 1 |
| `[QC]` tag | 184 | 1 |
| Contains a link | 1,138 | 464 |

Links are mostly ham in this data, which is the opposite of what an LLM expects.

**UIT-ViOCD:** 42 of 549 test rows (7.7%) are exact duplicates of train rows.

**UIT-ViHSD:** 802 of 6,680 test rows (12.0%) are exact duplicates of train rows, 878 (13.1%) have a near duplicate in train, and 205 distinct exact texts carry conflicting labels across combined train and test (`reports/data_cards/vihsd.md`).

**Bug found and fixed:** sklearn's `permutation_test_score(groups=...)` only shuffles inside groups. Most template groups are singletons, so its "null" equalled the observed score. The probe now permutes labels across all rows.

## Results (test macro-F1, mean over 10 seeds; written arms also averaged over 6 writes)

Written start minus random start, same seeds, with 95% bootstrap CI:

| Split | 8 labels | 16 | 64 | 256 | 512 | all |
|---|---|---|---|---|---|---|
| AG News | **+0.43** [0.39, 0.47] | +0.38 | +0.23 | +0.085 | +0.045 | −0.006 |
| SST-2 | **+0.17** [0.15, 0.20] | +0.19 | +0.11 | +0.067 | +0.054 | −0.015 |
| UIT-ViOCD | **+0.16** [0.13, 0.20] | +0.14 | +0.05 | +0.008 (n.s.) | −0.011 | −0.007 |
| VI SMS official | +0.09 [0.04, 0.13] | +0.01 (n.s.) | −0.02 (n.s.) | −0.025 | −0.017 | −0.032 |
| VI SMS dedup_grouped | +0.16 [0.11, 0.21] | +0.10 | +0.01 (n.s.) | −0.00 (n.s.) | −0.01 (n.s.) | −0.012 |
| VI SMS heldout_batch | +0.08 [0.03, 0.14] | −0.05 (n.s.) | +0.01 (n.s.) | −0.054 | −0.063 | −0.059 |

**What it means:**
1. **The written start saves labels on macro-F1 when labels are few,** on all four tasks. The gain shrinks as labels grow, as the plan predicted. **Co-primary metric caveat (`reports/secondary_metrics.md`):** on `PR-AUC` and VI SMS `recall@5%FPR`, `written` actually **loses** to `random` on `vi_sms/official` at every budget (−0.065 PR-AUC and −0.064 recall@5%FPR at 8 labels) and on `vi_sms/heldout_batch` at 8–16 labels (−0.070/−0.149 PR-AUC), while matching macro-F1's wins on all other 9 panels (+0.028 to +0.672 PR-AUC at 8 labels). The 8-label VI SMS macro-F1 gain is therefore a threshold/class-balance effect rather than better score ranking.
2. **The gain is knowledge, not the scale of the weights.** Shuffling the written weights across words of similar frequency loses on every split (AG News at 64 labels: −0.18 vs random).
3. **First-layer magnitudes matter modestly on harder/shifted tasks.** The sign-only start (which binarizes `W1` while keeping exact `b1`, `W2`, `b2`) stays within ~0.01 of full `written` on SST-2, ViOCD, DBpedia, and VSFC, but trails by **0.022–0.065** on `vi_sms/heldout_batch` (−0.059 at 0, −0.047 at 8, −0.065 at all), `banking77` (−0.049 at 0 & 8), `vi_sms/dedup_grouped` (−0.046 at 0), `vihsd` (−0.027 to −0.044), `ag_news` (−0.032 at 0), and `vsmec` (−0.022 at 0). Most of the gain is in word choice and polarity, with magnitudes adding a secondary lift.
4. **The written start beats the classic baselines when labels are few,** except on VI SMS official:
   - Against the better of TF-IDF + LR and NB at 8 labels: AG News +0.36, ViOCD +0.17, SST-2 +0.15, VI SMS heldout +0.13, VI SMS dedup +0.09.
   - On the official VI SMS split, NB is better (−0.04 at 8 labels).
   - Caveat (review): freezing LR `C = 10000` from binary `en_sms` under-regularized LR on multi-class datasets (−0.044 to −0.092 vs default `C = 1.0`), so do not claim `en_sms` tuning favoured the baselines (though `written` still beats `C = 1.0` LR comfortably on E5).
5. **With many labels, the written start can hurt on VI SMS,** especially on the held-out batches (−0.06). LLM priors such as "a link means scam" conflict with this dataset, where links are mostly ham. Training was short (tuned: lr 3e-3, at least 30 steps, 5 epochs), so wrong priors may not be unlearned. The longer-training check tests exactly this; see below.
6. **Freezing the written layer (WP-Spam style) gives a strong flat line.** It is the best arm at 8 labels on AG News, SST-2, and all five extension datasets (because `lr = 3e-3` slightly degrades written `W1` on tiny samples), but never improves, and loses badly with more labels. A warm start beats frozen written features once labels accumulate.
7. **Writers:**
   - At zero labels, Opus is ahead on the original English sets (AG News 0.76 vs 0.74, SST-2 0.70 vs 0.67; note `writes/sst2/opus_3.json` even had an off-by-one output-weight shift on units 11–15 that passed schema validation). This does not generalise to English: on DBpedia and Banking77 Astra is ahead (+0.021, +0.019).
   - On Vietnamese sets, Astra is ahead on 3 of 5 (ViOCD 0.82 vs 0.73, VI SMS official 0.63 vs 0.54, VSFC 0.70 vs 0.63), while Opus is slightly ahead on ViHSD (0.535 vs 0.529) and VSMEC (0.401 vs 0.397).
   - Both writers improve with training.
8. **English vs Vietnamese (RQ4 memorisation):** the largest gains are on the famous English benchmarks, confounded with language. Moreover, concrete corpus-recognition artefacts appeared even with dataset names hidden: Astra's Banking77 keyword writes literally included `"revolut"` (recognised from the 77 class names), and DBpedia's vocabulary exposed Wikipedia-dump boilerplate (`gmina`, `voivodeship`, `arctiidae`, `uss`, `hms`). The clean memorisation checks remain the held-out VI SMS batches and the planned fresh SMS / post-registration news sets.

**Label-savings table** (90% of the random start's full-data F1 as the target): the 90% rule is strict. Only on ViOCD does the written start reach it earlier (128 labels vs 256; signs only at 64). On AG News and SST-2 the written curve starts high but stays below 90% until all labels. See `reports/analysis.md`. The target rule was fixed *after* the grid ran; say so on the slides.

**Longer training (4× steps and epochs, 5 seeds; `reports/longtrain_x4.md`).** Paired written − random at 64 / 256 / 512 / all labels:

| Split | 64 | 256 | 512 | all |
|---|---|---|---|---|
| AG News | +0.19 | +0.07 | +0.03 | −0.004 |
| SST-2 | +0.07 | +0.05 | +0.03 | −0.008 |
| UIT-ViOCD | +0.04 | +0.01 | +0.006 | **+0.016** |
| VI SMS dedup_grouped | −0.03 (n.s.) | 0.00 | +0.007 | 0.00 |
| VI SMS official | −0.06 | −0.02 | −0.01 | −0.01 |
| VI SMS heldout_batch | −0.05 (n.s.) | −0.06 | −0.04 | −0.03 |

- **On AG News, SST-2 and ViOCD the low-budget gain survives 4× more training,** so it reflects useful prior regularisation on small samples rather than only faster optimisation. At `all` labels, 4× slightly overfits AG News/SST-2 while written still gains +0.016 on ViOCD.
- **On VI SMS, more training only removes the penalty on the dedup split.** On the held-out batches the wrong priors still cost 3–6 points.
- Longer training does not help the random start at "all" on the four original sets (AG News 0.878 vs 0.884), **but it does substantially help on VSMEC in the extension (`0.397 → 0.471`, +0.074)**, so the frozen short schedule starved the baseline on at least one harder multi-class task even with all labels.

## Cost-matched comparison (Nov 21; rules in `docs/PREREG.md`, full tables in `reports/economics.md`)

Strategies: A human labels only, B LLM-written start, C LLM labels a 500-text pool, B+C both, S pick the start by 4-fold CV on 16 labels, D LLM classifies every message. Costs are real agent $ (harness included); labels cost 1,000 VND = $0.04. Dense grid: `results/dense.csv`, 17,460 runs; figure `reports/figures/cost_curves.png`.

- **LLM unit costs:** a write costs $0.16–0.23 (rejected writes charged in). Labelling the 500-text pool costs $0.32–0.73, at 92–99% agreement with the gold labels.
- **C is the cheapest way to T90 on every Vietnamese panel, at every label price** ($0.49–0.73, zero human labels). On VI SMS heldout_batch, C with no human labels (0.907) is within 0.01 of 1,024 human labels (0.917), and the written start never reaches T90 below "all".
- **The written start pays on English:**
  - SST-2: B is cheapest to T90 at all four prices ($27 vs $2,694 for A).
  - AG News: B+C is cheapest ($8.87 vs $4,800 for A).
  - Value of one write in human labels: ~650 on AG News and SST-2, ~120–210 on ViOCD, ~20 on VI SMS official, ~0 on VI SMS heldout_batch.
- **D beats bag-of-words on quality** (200-text sample):
  - It ties on VI SMS official (0.921 vs the best BoW, 0.916).
  - It wins elsewhere by 0.035–0.16.
  - The pre-registered break-even (B within 0.02 of D) never triggers on the six original panels (it later triggers once on Banking77 in the extension, at 421k messages using all 10,003 labels; note Banking77's 200-text D score of 0.868 averages over the 74 classes present in the sample vs 0.834 over all 77).
  - Secondary reading, added after seeing this: the cheapest T90 build costs as much as running D on 410–500 Vietnamese messages, 7.5k AG News or 30k SST-2 messages. Above that volume the BoW model is cheaper, at a quality loss.
- **Rule S does not pay for its 16 CV labels on the six original panels.** There it picks the written start in 58–98% of runs, but on average lands 0.001–0.022 below the better of A and B. **Bug logged in review:** on all five extension datasets, the rarest class in the first 16 stratified labels has < 2 examples on every seed, so `_select_written()` silently fell back to `random` (`0% written`, `"not reached"`); Rule S conclusions apply only to the original six panels.
- **Process:** the first 26 labelling agents saw batches in file order, which is grouped by class. They were discarded unscored and rerun on shuffled batches (logged in PREREG).

## Extension: five harder datasets and training dynamics (Nov 21; rules in `docs/PREREG.md`)

New sets, all on official splits: VSFC topic (VI, 4 classes), VSMEC emotion (VI, 7), ViHSD hate speech (VI, 3), Banking77 intent (EN, 77; one written unit per class, hidden width 77), DBpedia-14 (EN, 14). Every prediction was written down before its run, and every result is reported, including the misses.

**Prediction verdicts:**

| Prediction | Verdict | Evidence |
|---|---|---|
| P1a: written > random at 8 labels on all five | ✅ confirmed | +0.22 to +0.73; every CI above 0 |
| P1b: largest on Banking77/DBpedia, smallest on VSMEC/ViHSD | ✅ confirmed | order ViHSD < VSMEC < VSFC < Banking77 < DBpedia |
| P2: gain at 8 labels rises with the number of classes (9 datasets) | ✅ confirmed (caveat) | Spearman ρ = +0.91, p = 0.001 (n = 9, pooling 4 seen + 5 new); on the 5 unseen datasets alone ρ = +0.80, p = 0.104 (n.s., non-monotonic: DBpedia > Banking77) |
| P3: at ≤256 labels the written start is faster *and* steadier | ⚠️ 4 of 11 panels | confirmed on AG News, DBpedia, VSFC, VSMEC; "faster" holds on 8 of 11 (all except the three VI SMS splits) |
| P4: B+C cheaper than A to T90 on every new dataset | ❌ 3 of 5 | VSFC 610×, VSMEC 305×, DBpedia 3,938×; on ViHSD and Banking77 B+C is slightly dearer than A ($962.62 vs $961.92, $401.18 vs $400.12) because neither reaches T90 below "all" |

**Written − random macro-F1** (official splits, 10 seeds, written averaged over 6 writes; `reports/main_ext.md`):

| Dataset | 8 labels | 64 | 512 | all |
|---|---|---|---|---|
| DBpedia-14 | **+0.73** [0.71, 0.75] | +0.39 | +0.12 | +0.001 |
| Banking77 | **+0.58** [0.57, 0.58] | +0.44 | +0.24 | −0.011 |
| VSFC topic | **+0.34** [0.32, 0.36] | +0.36 | +0.26 | +0.009 |
| VSMEC | **+0.28** [0.27, 0.30] | +0.26 | +0.23 | **+0.040** |
| ViHSD | **+0.22** [0.21, 0.22] | +0.22 | +0.21 | −0.026 |

**What it means:**
1. **Harder, many-class tasks are where drafting the classifier pays most.** The gain at 8 labels tracks the number of classes, and with 8 labels the written start beats what the random start reaches with 512 labels on every new dataset (frozen schedule). Even with zero labels it beats a random start given 512 labels and 4× training on all five (e.g. Banking77 0.596 vs 0.544, ViHSD 0.532 vs 0.410). Figure: `reports/figures/learning_curves_ext.png`.
2. **Knowledge, not scale, again.** On DBpedia and Banking77 the shuffled-words start falls below random as labels grow, reaching −0.53 and −0.39 at 512 labels. The signs-only start keeps most of the gain (trailing by 0.015–0.049 on E5). On ViHSD, VSMEC, VSFC (16–64 labels), and SST-2 (16 labels), shuffling still gives +0.01 to +0.04, consistent with preserved biases `b1`/`b2` transferring class priors.
3. **The short frozen schedule flatters the low-budget gap.** Under it, the written curve is nearly flat from 8 to 512 labels, and the random start sits near chance on ViHSD/VSMEC. With 4× training (`reports/longtrain_ext.md`), the random start improves a lot at 64–1,024 labels: at 256 labels, VSFC goes from 0.38 to 0.57 and DBpedia from 0.73 to 0.80. The written start still leads at every budget below "all": VSFC 0.654 vs 0.567 at 256, Banking77 0.744 vs 0.689 at 1,024.
4. **With all labels the written start does not hurt much:** −0.026 (ViHSD) to +0.040 (VSMEC). Under 4× training, VSMEC flips to −0.010.

**Training dynamics** (D1–D4, `reports/dynamics.md`, figures `dynamics_{64,all}.png`):
- On every new dataset at 16/64/256 labels, the written start begins above the random start's final F1 (D1 = 0 steps). At 30 steps the random start is still far behind: Banking77 0.17 vs 0.61 at 64 labels, DBpedia 0.50 vs 0.89.
- Spread across seeds (D3, per-write SD ratio written/random): 0.06–0.08 on DBpedia, 0.18–0.45 on VSFC, 0.44–0.50 on VSMEC. ViHSD is not clearly steadier. Banking77 at 16 labels is *less* steady (2.03×): with 16 labels for 77 classes, some classes get no example.
- Loss jitter (D4) is lower for the written start at 16–256 labels on every new set: 7–14× on DBpedia, 4–5× on Banking77, 3.3–4.3× on VSFC, 2.5–3.2× on ViHSD, 1.3–2× on VSMEC. At these budgets training is full-batch (n ≤ 256), so D4 measures how much the loss is still moving late in training, not minibatch noise; the same drop appears on VI SMS, where the written start does not help. With all labels (real minibatches) written jitter is higher on 10 of 11 panels. For "steadier", cite D3.
- VI SMS: no speed-up. With all labels, the written start never reaches the random start's final F1 on the official split, consistent with the wrong "link = scam" prior.

**Cost** (`reports/economics.md`; LLM unit costs: a write $0.33–0.66, the pool $0.35–0.68):
- Pool-label accuracy is lower on the new sets: 0.99 DBpedia, 0.87 VSFC/Banking77, 0.85 ViHSD, 0.68 VSMEC. C alone never reaches T90 under the frozen schedule, so on the new sets the saving comes from the written start (B), unlike the Vietnamese originals.
- 4× robustness check (`reports/longtrain_ext.md`): under the frozen T90 target, VSFC (610×) and VSMEC (305×) keep their ratios while **DBpedia falls from 3,938× to 18×** (A reaches T90 at 512 labels). **Review caveat (self-consistent 4× T90):** on VSMEC, 4× training raises `random@all` from 0.397 to 0.471, so a self-consistent 4× `T90 = 0.424` pushes B+C from 0 to 1,024 labels (`$41.69`) and B to `all`, collapsing VSMEC's ratio from 305×/84× to **2.9×** (against 4× A at 3,072 labels).
- D, the LLM classifying directly, beats every BoW model on VSMEC (0.66 vs 0.44), VSFC and DBpedia. It ties on ViHSD and is slightly behind on Banking77 (0.868 over 74 present classes [0.834 over all 77] vs 0.882, triggering break-even at 421k messages for B at `all` labels).

## Part 3: tests proposed by outside reviewers and the team (Nov 21; rules in `docs/PREREG.md` part 3, results in `reports/prospective.md`)

GPT-6.2-Astra (R1) and Claude Fable 5.2 (R2) read the results and proposed claims that could fail (T1–T9); T10–T13 were added by the team. The rules were registered before any of these runs (committed alongside results; strictly append-only in git), and every verdict is reported alongside a post-review small-sample Student-t / Holm-Bonferroni / Welch sensitivity appendix in `reports/prospective.md`.

| Test | Claim | Verdict | Key numbers |
|---|---|---|---|
| T1 | Random start reaches T90 by 2,048 labels (headline ratios partly grid artefacts) | ✅ | A crosses at 1,536 (VSFC, VSMEC, 4× training) and 2,048 (AG News, SST-2). Ratios fall to ~9× AG News, 3× SST-2, 82× VSFC, 84× VSMEC |
| T2 | Written start beats a class-name-only start | ✅ | at 8 labels: +0.46 AG News, +0.52 DBpedia, +0.32 Banking77 |
| T3 | A gentle schedule (lr × 0.1, 4× steps) lets labels improve the draft | ✅ (5 of 8, minimum needed) | at 256 labels: +0.024 AG News, +0.036 Banking77; ~0 on VSFC and VSMEC; +0.11 to +0.25 on VI SMS |
| T4 | Untuned written start beats the best of 18 tuned random-start configs | ✅ 15/15 cells | at 256 labels: +0.24 Banking77, +0.09 DBpedia, +0.06 VSFC; at 1,024 the tuned random start ties or wins on Banking77 (−0.011) |
| T4b | Gain survives up to 16× more training for random (fresh seeds 20–39) | ✅ | pooled +0.19, lower bound +0.19, 5 of 5 |
| T5 | Written beats TF-IDF over 8–512 labels on the new datasets | ✅ | area +0.18 to +0.40; zero-label written beats the best TF-IDF trained on 256 labels on 5 of 5 |
| T5b | Written beats both TF-IDF models at 256 labels (fresh seeds) | ✅ | pooled +0.126; DBpedia smallest (+0.042) |
| T6 | Written network is more than an additive keyword table | ❌ | pooled +0.0115 < 0.015. Non-additive only on Banking77 (+0.033) and ViHSD (+0.018); elsewhere the network acts like a weighted keyword list |
| T7 | Training learns useful links the writer never wrote | ✅ | +0.021 AG News, +0.031 Banking77, +0.013 VSFC |
| T8 | All-label ensemble with written starts beats all-random | ❌ | 0 of 9 panels better; VI SMS worse (−0.017). At 64 labels, averaging the 6 writes helps on 7 of 9 (+0.014 to +0.048), ties on VI SMS, and hurts on VSFC (−0.008) |
| T9 | Zero-label written model beats few-shot fine-tuned encoders (DistilBERT / PhoBERT-base-v2) at 16 and 64 labels | ❌ (16: 7 of 9 boot / 5 of 9 t-CI; 64: 4 of 9) | At 16 labels it wins on 7/9 under boot_ci (5/9 under paired t-CI: SST-2 p=0.114 and AG News p=0.244 cross 0). At 64 it wins on Banking77 (+0.47), VSFC (+0.18), VSMEC (+0.11) and ViHSD (+0.10). Note Banking77 at b=16 has at most 16/77 classes present (ceiling 0.208) and 200 steps under-trains a 77-class head. The encoder overtakes it at 64 on AG News, SST-2, ViOCD and DBpedia (0.949 vs 0.887), and at 256 on VSFC (and n.s. on VSMEC) |
| T10a | Averaging written-model and encoder probabilities beats both (16 and 64 labels) | ❌ (16: 2 of 9; 64: 1 of 9) | Beats both at 16 on AG News (0.806 vs 0.739 / 0.735) and DBpedia (0.901 vs 0.887 / 0.647); at 64 only on VSMEC. Mostly lands between the two |
| T10b | Encoder fine-tuned on top of the frozen written model beats both | ❌ (0 of 9 at either budget) | R stays near W and is worse than the better component on 17 of 27 panels. **Confirmed cause (review):** `hybrid.py` passes W's *in-sample* logits on `idx` (already 88–100% train accuracy, CE 0.013–0.228), starving R of gradients; residual fine-tuning on `W@0` or OOF W was not tested |
| T10c | Fusion is rarely worse than its better component | ❌ (9 of 27, allowed ≤ 3) | Hurts where one side dominates: DBpedia at 64 and 256 (−0.03), ViHSD at 16 and 64 (−0.13, −0.06). Safe and helpful at 256 on VSMEC (+0.058) and VI SMS (+0.007) |
| T11a | BERT distilled from the zero-label written model, then fine-tuned (D), beats plain BERT (E) | ✅ (16: 8 of 9; 64: 7 of 9; robust to t-CI & Holm) | at 16: +0.39 VSFC, +0.31 DBpedia, +0.17 SST-2, +0.11 AG News. At 256 it ties or wins everywhere except VI SMS (−0.019) |
| T11b | D beats both the written model and E | ✅ boot / ❌ t-CI (16: 6/9 boot, **4/9 t-CI**; 64: 5/9 boot & t-CI; **3/9 Holm**) | **Borderline at n=6 seeds:** vsfc_topic (D−W p=0.056) and vsmec (p=0.111) flip under paired t-CI at 16. Fails on Banking77 (D@0=0.17, D@16=0.06 vs W=0.60: 250 steps at lr 2e-5 under-trains 77 classes and 16-label fine-tuning forgets unseen classes) |
| T11c | With zero labels, the BERT student beats its written teacher | ✅ (5 of 9, exact threshold; robust to t-CI & Holm) | +0.14 SST-2, +0.11 AG News, +0.10 VI SMS, +0.08 DBpedia (0.964), +0.03 ViOCD (all 5 p ≤ 0.002). Worse on Banking77 (−0.42); VSMEC (−0.043, t p=0.073) and ViHSD (−0.043, t p=0.131) are n.s. under t-CI. Zero-label D matches E@64–256 on SST-2, AG News and DBpedia |
| T12 | The T11 gain needs the written knowledge: a teacher with shuffled word weights does worse | ✅ (0: 9/9; 16: 8/9; 64: 8/9; robust to t-CI) | At 0 labels a shuffled teacher gives a collapsed/wrong student (AG News 0.13, DBpedia 0.04). With labels S is worse than E on 5 panels (AG News −0.07, SST-2 −0.07, ViOCD −0.07), but **beats E** at 16 on VSFC (+0.048) and ViHSD (+0.025) via unshuffled output biases. Rules out arbitrary soft-target steps, not benign unsupervised domain adaptation (MLM) |
| T13 | Written weights beat LLM-written keyword rules at zero labels (the brief's reference model) | ✅ boot / ❌ t-CI & Welch (6/9 boot, **4/9 t-CI & Welch**) | +0.17 Banking77, +0.12 SST-2, +0.06 VSMEC/DBpedia, +0.04 VSFC/ViHSD (VSFC p_t=0.074/p_w=0.054, ViHSD p_t=0.051/p_w=0.056). Ties on ViOCD/AG News; K ahead on VI SMS (−0.054 n.s.; confirmed 0/6 VI SMS keyword lists contain bare `<url>`). Caveats: W@0 saw the 2,000-term corpus vocabulary while K saw none, and `"Punctuation is dropped"` caused 243 dead contractions + 85 dropped >3-token keywords on Banking77 (fixing contractions adds +0.007). TF-IDF LR or random MLP needs 16 (VI SMS) to 512 (Banking77) labels to beat K |

**What it changes:**
- **Defensible now:** the low-label macro-F1 gain is not an artefact of an undertrained or untuned baseline (T4, T4b), not class-name string matching (T2), and holds against TF-IDF on the new datasets (T5, T5b; even with `C = 1.0` LR).
- **Training does add something:** with a gentler schedule the draft improves from labels (T3), and the network learns links the writer never wrote (T7). The improvement is small below 256 labels on most panels.
- **Retract or soften:**
  - The frozen cost multipliers (610×, 541×, 305×, 3,938×) are mostly grid/schedule artefacts; quote the T1 ratios (~9× AG News, ~3× SST-2, ~82× VSFC) and the self-consistent 4× VSMEC ratio (**~2.9×**).
  - "Beats random on all 11 panels at 8 labels" holds for macro-F1 only, not PR-AUC / recall@5%FPR on VI SMS.
  - "The network does more than keywords" is not supported at zero labels (T6), and T13 is borderline under small-sample t-tests (4/9) and asymmetric on vocabulary access.
  - "A better final model via ensembles" is still not supported (T8).
- **Against pretrained encoders (T9):** the written draft's niche is ≤ 16 labels, many-class tasks, and Vietnamese tasks with implicit cues. There it beats a fine-tuned 66–135M-parameter encoder using a 2,000-word bag-of-words MLP on CPU. With 64+ labels the encoder wins on most English sets and the easier Vietnamese ones. PhoBERT used `pyvi` segmentation, not VnCoreNLP, which may understate it slightly.
- **Combining with an encoder (T10, T11):** how the two are combined matters.
  - Mixing outputs (fusion) does not beat both, and in-sample residual stacking on fitted W (T10b) starves the encoder of gradients.
  - Using the draft as a zero-label teacher for BERT reliably beats plain few-shot BERT (T11a: 7–8/9, robust to t-CI/Holm) and beats its own written teacher at zero labels on 5/9 datasets (T11c, exact threshold, robust to t-CI/Holm). Beating *both* W and E simultaneously (T11b) is promising but borderline at `n = 6` seeds (6/9 boot → 4/9 t-CI at 16; 3/9 Holm). T12 confirms the written word mapping beats a shuffled teacher (though a clean MLM control on the 4,000 unlabelled texts remains open).
  - Exploratory, not registered: fusion gains when the two components are close (Spearman −0.46 between their gap and fusion's gain). Across the 27 panels it averages 0.696 against 0.672 for W, 0.600 for E and 0.704 for picking the better one with hindsight.
  - Caveats for T11:
    - the encoder recipe was not tuned;
    - distillation fails on Banking77 (77 classes);
    - `n = 6` seeds (with seeds 0–2 Astra, 3–5 Opus) makes T11b fragile under Student-t CIs and Holm correction, and seed CIs omit test-set sampling variance.

**Error analysis** (`reports/error_analysis.md`, descriptive, updated with exact ReLU pushes and gain decomposition):
- **Distillation improves both covered and uncovered texts (not coverage alone).** On test texts with no written term, W@0 is near chance on AG News (0.24), DBpedia (0.12), and SST-2 (0.50), while D@0 recovers to 0.76, 0.86, and 0.78. However, on AG News (5% uncovered), DBpedia (1% uncovered), VI SMS (4% uncovered, where D@0 is actually worse on uncovered texts, 0.52 vs 0.64), and SST-2 (14% uncovered), the majority of D@0's overall accuracy gain comes from **covered texts** (+0.07 to +0.10), where BERT denoises noisy bag-of-words predictions using full-text context. On Banking77 every text is covered and the student is worse everywhere, pointing to a 77-class optimisation problem.
- **Who is right when they disagree.** With 16 labels the written model is right in most disagreements on VSFC (67% vs 24%), DBpedia (75% vs 15%) and Banking77 (58% vs 2%). With 64 labels the encoder wins most of them on AG News, SST-2, ViOCD and DBpedia, which is the T9 crossover seen text by text.
- **Wrong priors, measured (exact single-term ReLU push `f(e_t) − f(0)`).**
  - VI SMS: 5 of 6 writes push `<url>` toward spam alone (median exact push +1.63; 957 ham vs 420 spam training messages contain a link; 1 Astra write is 0.00 alone due to negative hidden biases), and 3–4 of 6 writes mis-sign `tại <url>` (337/48), `truy cap` (299/7), `truy cập` (269/7), `choi` (124/5), `lh` (653/7), and `lh <num>` (406/0).
  - ViOCD: `đầy đủ` and `hay` are pushed toward non-complaint by all 6 writes but lean toward complaint in the labels [likely a review template in the data; not tested].
  - SST-2: no term is wrong in 3 or more writes.

## Part 4: follow-up confirmatory tests & review-driven diagnostics (Nov 22; rules in `docs/PREREG.md` part 4, results in `reports/part4.md`)

All 9 confirmatory tests were pre-registered in `docs/PREREG.md` (pre-run SHA-256 `17de46aa…9a6ccf`) before any Part 4 run and scored with exact paired Student-t 95% CIs (with directional Holm-Bonferroni & write-clustered sensitivity).

| Test | Claim | Verdict | Key numbers |
|---|---|---|---|
| T5c | Written beats default-regularised TF-IDF+LR (`C = 1.0`) on E5 | ✅ | area `+0.173` to `+0.385` (5/5 t-CI & Holm); `W@0 ≥ best@256` on 5/5 (`C = 0.1` also lags written on all E5) |
| T12b | Distilled BERT (`D`) beats 250-step dynamic MLM (`M`) at 16 & 64 | ✅ | `D > M` on **8/9 at 16** (Holm 6/9: VSFC `+0.359*`, DBpedia `+0.303*`, VSMEC `+0.179*`, SST-2 `+0.167*`, ViHSD `+0.133*`) and **6/9 at 64** (Holm 6/9). Benign MLM helps over `E` (`+0.069*` VSFC@64, `+0.025*` ViHSD@256) and catches up to `D` on binary `vi_ocd@64` (`+0.002 n.s.`) and `sst2@64` (`+0.019 n.s.`) |
| T10b-R0a | Fair residual (`R0` on frozen `W@0`) beats leaky `R` at 64 | ❌ | `W@0` removes gradient starvation (`W0 train CE = 0.42–2.28`), lifting `R0 > R` on 4/9 at 64 (Holm 0/9; needed ≥ 5/9) |
| T10b-R0b | Fair residual (`R0`) beats both `W` and `E` at 16 & 64 | ❌ | 0/9 at 16, 1/9 (`vsmec`) at 64. Distillation `D` still beats `R0` on 6/9 at 64 (`+0.073` to `+0.115*`): T10b's failure is architectural, not just in-sample leakage |
| T11b-12 | With `n = 12` seeds (`df = 11`), `D` beats both `W` and `E` | ❌ | At 16: **4/9** (Holm 4/9, write-clustered `n=6`: 4/9; `vsfc_topic +0.013 n.s.`, `vsmec -0.004 n.s.` tie `W`). At 64: **6/9** (Holm 5/9, write-clustered 5/9; `vi_ocd` becomes significant: `D − E = +0.019*`, `D − W = +0.084*`). `T11a-12` (`D > E`) is 9/9@16 & 8/9@64 (Holm); `T11c-12` (`D@0 > W@0`) is 5/9 (Holm & write-clustered) |
| T11-B77a | Banking77 fixed distillation (`1,000` steps, head LR `1e-3`, `T = 2.0`) beats `W@0` | ✅ | `D_b77@0 = 0.636` vs `W@0 = 0.596` (`+0.039 [+0.026, +0.053]*`, up from `0.174`) |
| T11-B77b | Banking77 unlabelled KL-anchor replay beats `W` at 16 & 64 and beats plain FT at 16 | ✅ | At 16 (`b < C`): KL replay `0.639` vs plain FT `0.575` (`+0.064*`), `W@16 = 0.583` (`+0.056*`), `E@16 = 0.033`. At 64/256 (`b ≥ C`), plain FT overtakes KL replay (`0.679`/`0.742` vs `0.669`/`0.714`), isolating the forgetting crossover |
| T14 | ViHSD gains survive removing 12.3% exact train-test overlaps & 98 conflicts (`n_clean = 5,845 / 6,680`) | ✅ | `written > random` `+0.218*` at 8 to `+0.202*` at 256; `D > E` `+0.130*` at 16, `+0.122*` at 64, `+0.054*` at 256 |
| T16-url | Zeroing `<url>` in written `W1` improves VI SMS `official` PR-AUC at 8 & 64 | ✅ | Raises `official` PR-AUC at every budget (`+0.042*` at 0, `+0.036*` at 8, `+0.023*` at 64, `+0.018*` at all); zeroing top-6 wrong-sign terms raises `b = 0` PR-AUC `0.414 → 0.491` and `r@5%` `0.120 → 0.166`. Hurts on `dedup_grouped` (`-0.03*`) and `heldout_batch@64+`, isolating the conflict to carrier-ham templates |

**Part 4 diagnostic highlights (`reports/part4.md`):**
- **Prior regularisation (`T16`):** clean regime split — L2-to-init anchoring (`λ = 0.1`) and `gentle_x4` help good-prior tasks (`+0.01–0.02` on SST-2, VSFC, ViHSD, Banking77@16), whereas `fast_x4` (`3× lr, 4× steps`) uniquely helps VI SMS (`+0.018–0.047` at 256: heldout `0.838 → 0.885`) while crashing good-prior tasks (`−0.16` to `−0.34`).
- **Rule S2 (class-safe selection):** replacing broken 4-fold `W` CV with `W@0` vs 4-fold `random` CV fixes the `k < 2` extension bug (`100%` written on AG News, VSFC, VSMEC, Banking77, DBpedia; `80–85%` on ViHSD/ViOCD; `57–68%` on VI SMS).
- **Vietnamese robustness (`T15`) & PhoBERT segmentation:** under diacritic stripping (`nodiac`), `D@64` beats both `W@64` and `E@64` on 4/5 VI sets (`vsfc_topic 0.489` vs `0.253`/`0.357`; `vi_ocd 0.736` vs `0.505`/`0.716`), and even `D@0` beats `E@64` on average across all 5 VI sets under `nodiac` and `teencode`. On `vi_sms`, `W@0` loses only `−0.010` (`0.583 → 0.573`) under `nodiac` because unaccented SMS tokens already exist in the 2,000-term vocab; on `vihsd`, `W@0/64` (`0.429`/`0.425`) outscores PhoBERT (`0.374`/`0.371`) under `nodiac`. `pyvi` word segmentation significantly helps PhoBERT `D` on formal `vsfc_topic` (`+0.021*` at 16, `+0.033*` at 64), with a slight n.s. dip on noisy `vi_sms` (`−0.028`/`−0.006`).
- **T13-diag:** fixing unspaced contractions (254 on Banking77) adds only `+0.0067` F1; `oov_test` is `17.7–51.6%` across Vietnamese & Banking77 sets (`in_2k_vocab` `21–59%`). Turnkey matched-vocabulary `scripts/keyword_rules_v2.py` + `scripts/collect_keywords_v2.sh` is ready for online `omp` runs.

## Process notes

- **Writes:**
  - Each write ran in a fresh agent whose only tool call was one read of `writes/<dataset>/prompt.md`, checked in every transcript.
  - Two Opus SST-2 replies added extra JSON keys (`"_"`, `"name2"`). They were rejected by the schema, kept with the reason, and redone as `opus_4` and `opus_5`.
  - Extension: 2 of 30 writes were rejected and redone in the same way (logged in PREREG). DBpedia `opus_2` had a unit with 61 terms (limit 60), redone as `opus_4`. Banking77 `astra_3` returned invalid JSON, redone as `astra_4`. New prompts are long, so the transcript check allows several paginated reads of the agent's own prompt file and nothing else.
- **Tuning:**
  - Round 1 put every winner on the edge of its grid, so the grids were widened once.
  - Logistic regression needed `class_weight="balanced"`: without it, it predicts only the majority class at 16–64 labels.
- **The crash on Nov 20 was ours.** Two scripts started 20 worker processes each, and each worker loads CUDA DLLs. All grids are now capped at 4 workers (`WARMDRAFT_WORKERS`).

## Open items

- **Longer-training check:** done (above), also for the new datasets.
- **Fresh SMS set** (member A, from today): at least 100 messages, two annotators, κ.
- **Tier 2/3 work still to do:**
  - ~~pseudo-label baseline at equal API cost~~ and ~~the LLM classifying directly~~: done (above);
  - ~~prior-regularisation experiment~~: done (Part 4 `T16`);
  - ~~PhoBERT / DistilBERT few-shot~~ (T9), ~~written model + encoder hybrids~~ (T10, T10b-R0) and ~~distillation~~ (T11, T11-ext, T11-B77): done;
  - ~~shuffled-write teacher control for T11~~ (T12), ~~250-step MLM domain-adaptation control~~ (T12b), ~~keyword-rule baseline~~ (T13 + offline T13-diag), ~~error analysis~~ (`reports/error_analysis.md`), ~~Gradio demo~~ (`app/demo.py`): done;
  - ~~tokenisation and robustness ablations~~: done (Part 4 `T15`: diacritic stripping, teencode, PhoBERT `pyvi` vs raw);
  - fresh post-registration news set (R2) and prospective SMS collection (R1) — turnkey evaluator ready at `scripts/eval_fresh.py`;
  - online matched-vocabulary T13-v2 keyword collection (`scripts/keyword_rules_v2.py` + `scripts/collect_keywords_v2.sh`, requires `omp` API access).
- **Email the lecturer** to confirm Hướng 1, the topic, and that "3/12" means 3 December: draft in `docs/email_lecturer.md`, to be sent by a team member.
