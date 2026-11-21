# Progress: 21 Nov 2026

The Nov 20–22 setup is done, and so are the Nov 23–27 pilot, the 24 LLM writes and the full main grid. The cost-matched comparison and the extension are also done: five harder datasets, training dynamics, and a 4× training check. Everything ran locally: the bag-of-words (BoW) grids on CPU with 4 workers; no GPU was needed so far.

## Done

| Plan item | Status | Where |
|---|---|---|
| Environment (`uv`, Python 3.12, torch 2.14.1+cu130; CUDA sees the RTX 3060 Laptop) | ✅ | `pyproject.toml`, `uv.lock` |
| Loaders for 5 datasets, pinned to Hugging Face commits | ✅ | `src/warmdraft/data.py` |
| VI SMS audit: leakage, template groups, batches, surface cues, within-class batch probe | ✅ | `reports/data_cards/vi_sms_audit.md` |
| Three VI SMS splits (official / dedup_grouped / heldout_batch) | ✅ | `data/splits/vi_sms/` |
| Short data cards for ViOCD, SST-2, AG News, English SMS | ✅ | `reports/data_cards/` |
| Tuning on English SMS Spam only, then frozen | ✅ | `configs/frozen.json`, `reports/tuning/` |
| TF-IDF + LR / NB baselines on all 6 evaluation splits, 9 budgets × 10 seeds | ✅ | `reports/baselines.md` |
| Writer prompt, JSON schema, parser, control arms | ✅ | `src/warmdraft/writer/` |
| 24 accepted writes: Opus 5.5 and GPT-6.2-Astra × 3 × 4 datasets | ✅ | `writes/` |
| Pilot (VI SMS) | ✅ | `reports/pilot_vi_sms.md` |
| Main grid: 5 starting points × 6 splits × 9 budgets × 10 seeds × 6 writes = 13,140 runs | ✅ | `results/main.csv`, `reports/main.md` |
| Figure, label-savings table, comparison with classic baselines, per-writer table | ✅ | `reports/analysis.md`, `reports/figures/learning_curves.png` |
| Annotation guideline for the fresh SMS set | ✅ | `docs/annotation_guideline.md` |
| Cost-matched comparison (A/B/C/B+C/S/D), pre-registered | ✅ | `docs/PREREG.md`, `reports/economics.md` |
| Extension, pre-registered: 5 harder datasets, 30 writes, 30 labelling/direct runs; main grid (10,950 runs), dense cost grid (14,550), dynamics trace (3,080), 4× check (2,625) | ✅ | `reports/extension.md`, `reports/dynamics.md`, `reports/longtrain_ext.md` |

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
1. **The written start saves labels when labels are few,** on all four tasks. The gain shrinks as labels grow, as the plan predicted.
2. **The gain is knowledge, not the scale of the weights.** Shuffling the written weights across words of similar frequency loses on every split (AG News at 64 labels: −0.18 vs random).
3. **Magnitudes barely matter.** The sign-only start is within about 0.01 of the full written start almost everywhere. The knowledge is in which words, and in which direction, not in the exact numbers.
4. **The written start beats the classic baselines when labels are few,** except on VI SMS official:
   - Against the better of TF-IDF + LR and NB at 8 labels: AG News +0.36, ViOCD +0.17, SST-2 +0.15, VI SMS dedup +0.09.
   - On the official VI SMS split, NB is better (−0.04 at 8 labels).
5. **With many labels, the written start can hurt on VI SMS,** especially on the held-out batches (−0.06). LLM priors such as "a link means scam" conflict with this dataset, where links are mostly ham. Training was short (tuned: lr 3e-3, at least 30 steps, 5 epochs), so wrong priors may not be unlearned. The longer-training check tests exactly this; see below.
6. **Freezing the written layer (WP-Spam style) gives a strong flat line.** It is the best arm at 8 labels on AG News and SST-2, but never improves, and loses badly with more labels. A warm start beats frozen written features.
7. **Writers:**
   - At zero labels, Opus is ahead on the original English sets (AG News 0.76 vs 0.74, SST-2 0.70 vs 0.67). This does not generalise to English: on DBpedia and Banking77 Astra is ahead (+0.021, +0.019).
   - Astra is ahead on the Vietnamese sets (ViOCD 0.82 vs 0.73, VI SMS official 0.63 vs 0.54).
   - Both writers improve with training.
8. **English vs Vietnamese:** the largest gains are on the famous English benchmarks. Per the plan, this fits memorisation but is confounded with language. The held-out VI SMS batches show the smallest and least stable gain.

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

- **On AG News, SST-2 and ViOCD the gain survives 4× more training,** so it is lasting generalisation, not just faster optimisation. On ViOCD the written start is even better with all labels.
- **On VI SMS, more training only removes the penalty on the dedup split.** On the held-out batches the wrong priors still cost 3–6 points.
- Longer training does not help the random start at "all" (AG News 0.878 vs 0.884), so the tuned short schedule was not starving the baseline.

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
  - The pre-registered break-even (B within 0.02 of D) never triggers.
  - Secondary reading, added after seeing this: the cheapest T90 build costs as much as running D on 410–500 Vietnamese messages, 7.5k AG News or 30k SST-2 messages. Above that volume the BoW model is cheaper, at a quality loss.
- **Rule S does not pay for its 16 CV labels.** It picks the written start in 58–98% of runs, but on average lands 0.001–0.022 below the better of A and B.
- **Process:** the first 26 labelling agents saw batches in file order, which is grouped by class. They were discarded unscored and rerun on shuffled batches (logged in PREREG).

## Extension: five harder datasets and training dynamics (Nov 21; rules in `docs/PREREG.md`)

New sets, all on official splits: VSFC topic (VI, 4 classes), VSMEC emotion (VI, 7), ViHSD hate speech (VI, 3), Banking77 intent (EN, 77; one written unit per class, hidden width 77), DBpedia-14 (EN, 14). Every prediction was written down before its run, and every result is reported, including the misses.

**Prediction verdicts:**

| Prediction | Verdict | Evidence |
|---|---|---|
| P1a: written > random at 8 labels on all five | ✅ confirmed | +0.22 to +0.73; every CI above 0 |
| P1b: largest on Banking77/DBpedia, smallest on VSMEC/ViHSD | ✅ confirmed | order ViHSD < VSMEC < VSFC < Banking77 < DBpedia |
| P2: gain at 8 labels rises with the number of classes (9 datasets) | ✅ confirmed | Spearman ρ = +0.91, p = 0.001 |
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
2. **Knowledge, not scale, again.** On DBpedia and Banking77 the shuffled-words start falls below random as labels grow, reaching −0.53 and −0.39 at 512 labels. The signs-only start keeps most of the gain. On ViHSD and VSMEC, shuffling still gives +0.01 to +0.04, so a small part of the gain there comes from scale and bias rather than word choice.
3. **The short frozen schedule flatters the low-budget gap.** Under it, the written curve is nearly flat from 8 to 512 labels, and the random start sits near chance on ViHSD/VSMEC. With 4× training (`reports/longtrain_ext.md`), the random start improves a lot at 64–1,024 labels: at 256 labels, VSFC goes from 0.38 to 0.57 and DBpedia from 0.73 to 0.80. The written start still leads at every budget below "all": VSFC 0.654 vs 0.567 at 256, Banking77 0.744 vs 0.689 at 1,024.
4. **With all labels the written start does not hurt much:** −0.026 (ViHSD) to +0.040 (VSMEC). Under 4× training, VSMEC flips to −0.010.

**Training dynamics** (D1–D4, `reports/dynamics.md`, figures `dynamics_{64,all}.png`):
- On every new dataset at 16/64/256 labels, the written start begins above the random start's final F1 (D1 = 0 steps). At 30 steps the random start is still far behind: Banking77 0.17 vs 0.61 at 64 labels, DBpedia 0.50 vs 0.89.
- Spread across seeds (D3, per-write SD ratio written/random): 0.06–0.08 on DBpedia, 0.18–0.45 on VSFC, 0.44–0.50 on VSMEC. ViHSD is not clearly steadier. Banking77 at 16 labels is *less* steady (2.03×): with 16 labels for 77 classes, some classes get no example.
- Loss jitter (D4) is lower for the written start at 16–256 labels on every new set: 7–14× on DBpedia, 4–5× on Banking77, 3.3–4.3× on VSFC, 2.5–3.2× on ViHSD, 1.3–2× on VSMEC. At these budgets training is full-batch (n ≤ 256), so D4 measures how much the loss is still moving late in training, not minibatch noise; the same drop appears on VI SMS, where the written start does not help. With all labels (real minibatches) written jitter is higher on 10 of 11 panels. For "steadier", cite D3.
- VI SMS: no speed-up. With all labels, the written start never reaches the random start's final F1 on the official split, consistent with the wrong "link = scam" prior.

**Cost** (`reports/economics.md`; LLM unit costs: a write $0.33–0.66, the pool $0.35–0.68):
- Pool-label accuracy is lower on the new sets: 0.99 DBpedia, 0.87 VSFC/Banking77, 0.85 ViHSD, 0.68 VSMEC. C alone never reaches T90 under the frozen schedule, so on the new sets the saving comes from the written start (B), unlike the Vietnamese originals.
- 4× robustness check: VSFC (610×) and VSMEC (305×) keep their ratios because the random start still needs all labels. **DBpedia falls from 3,938× to 18×**: with 4× training, A reaches T90 at 512 labels, so that headline number was mostly the short schedule.
- D, the LLM classifying directly, beats every BoW model on VSMEC (0.66 vs 0.44), VSFC and DBpedia. It ties on ViHSD and is slightly behind on Banking77 (0.868 vs 0.882).

## Part 3: tests proposed by outside reviewers (Nov 21; rules in `docs/PREREG.md` part 3, results in `reports/prospective.md`)

GPT-6.2-Astra (R1) and Claude Fable 5.2 (R2) read the results and proposed claims that could fail; T10–T11 were added by the team. The rules were registered before any of these runs, and every verdict is reported.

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
| T8 | All-label ensemble with written starts beats all-random | ❌ | 0 of 9 panels better; VI SMS worse (−0.017). At 64 labels, averaging the 6 writes helps on 7 of 9 (+0.014 to +0.048) |
| T9 | Zero-label written model beats few-shot fine-tuned encoders (DistilBERT / PhoBERT-base-v2) at 16 and 64 labels | ❌ (16: 7 of 9 ✓; 64: 4 of 9, needed 5) | At 16 labels it wins on all except VI SMS (−0.16) and ViOCD (tie). At 64 it still wins on Banking77 (+0.47), VSFC (+0.18), VSMEC (+0.11) and ViHSD (+0.10). The encoder overtakes it at 64 on AG News, SST-2, ViOCD and DBpedia (0.949 vs 0.887), and at 256 on VSFC (and, not significantly, VSMEC: 0.403 vs 0.398). It never does on ViHSD or Banking77 within 256 |
| T10a | Averaging written-model and encoder probabilities beats both (16 and 64 labels) | ❌ (16: 2 of 9; 64: 1 of 9) | Beats both at 16 on AG News (0.806 vs 0.739 / 0.735) and DBpedia (0.901 vs 0.887 / 0.647); at 64 only on VSMEC. Mostly lands between the two |
| T10b | Encoder fine-tuned on top of the frozen written model beats both | ❌ (0 of 9 at either budget) | R stays near W and is significantly worse than the better component on 17 of 27 panels. Likely cause (not tested): the frozen written logits already fit the few labelled examples, so the encoder gets little gradient |
| T10c | Fusion is rarely worse than its better component | ❌ (9 of 27, allowed ≤ 3) | Hurts where one side dominates: DBpedia at 64 and 256 (−0.03), ViHSD at 16 and 64 (−0.13, −0.06). Safe and helpful at 256 on VSMEC (+0.058) and VI SMS (+0.007) |
| T11a | BERT distilled from the zero-label written model, then fine-tuned (D), beats plain BERT (E) | ✅ (16: 8 of 9; 64: 7 of 9) | at 16: +0.39 VSFC, +0.31 DBpedia, +0.17 SST-2, +0.11 AG News. At 256 it ties or wins everywhere except VI SMS (−0.019) |
| T11b | D beats both the written model and E | ✅ (16: 6 of 9; 64: 5 of 9, exactly the threshold) | Fails on Banking77: distillation reaches only 0.17 at 0 labels and 0.06 at 16, against 0.60 for the written model. Likely cause (not tested): 250 steps is too short for a 77-class head |
| T11c | With zero labels, the BERT student beats its written teacher | ✅ (5 of 9, exactly the threshold) | +0.14 SST-2, +0.11 AG News, +0.10 VI SMS, +0.08 DBpedia (0.964), +0.03 ViOCD. Worse on Banking77, VSMEC, ViHSD. Zero-label D matches E trained on 64–256 labels on SST-2, AG News and DBpedia |
| T12 | The T11 gain needs the written knowledge: a teacher with shuffled word weights does worse | ✅ (0: 9 of 9; 16: 8 of 9; 64: 8 of 9) | at 0 labels a shuffled teacher gives a useless student (AG News 0.13, DBpedia 0.04 vs 0.86, 0.96). With labels it is no better than plain BERT (S − E ≈ 0 or negative, e.g. AG News −0.07 at 16). The extra unlabelled texts and steps alone do not explain T11 |
| T13 | Written weights beat LLM-written keyword rules at zero labels (the brief's reference model) | ✅ (6 of 9) | +0.17 Banking77, +0.12 SST-2, +0.06 VSMEC/DBpedia, +0.04 VSFC/ViHSD. Ties on ViOCD and AG News. On VI SMS the keyword rules are ahead (−0.054, not significant). Likely reason, not tested: no keyword list has a bare `<url>` keyword, so the rules avoid the "link = scam" prior. TF-IDF or the random MLP needs 16 (VI SMS) to 512 (Banking77) labels to beat the keyword rules, and on VSFC, VSMEC and ViHSD only all labels do |

**What it changes:**
- **Defensible now:** the low-label gain is not an artefact of an undertrained or untuned baseline (T4, T4b), not class-name string matching (T2), and holds against TF-IDF on the new datasets (T5, T5b).
- **Training does add something:** with a gentler schedule the draft improves from labels (T3), and the network learns links the writer never wrote (T7). The improvement is small below 256 labels on most panels.
- **Retract or soften:**
  - The cost multipliers (610×, 541×, …) are mostly grid artefacts; quote the T1 ratios instead.
  - "The network does more than keywords" is not supported at zero labels (T6).
  - "A better final model via ensembles" is still not supported (T8).
- **Against pretrained encoders (T9):** the written draft's niche is ≤ 16 labels, many-class tasks, and Vietnamese tasks with implicit cues. There it beats a fine-tuned 66–135M-parameter encoder using a 2,000-word bag-of-words MLP on CPU. With 64+ labels the encoder wins on most English sets and the easier Vietnamese ones. PhoBERT used `pyvi` segmentation, not VnCoreNLP, which may understate it slightly.
- **Combining with an encoder (T10, T11):** how the two are combined matters.
  - Mixing outputs (fusion) or stacking BERT on the frozen draft does not beat both.
  - Using the draft as a zero-label teacher for BERT does, on 5–6 of 9 datasets. It is the strongest result of the project, and the shuffled-teacher control (T12) shows the gain comes from the written knowledge, not from the extra unlabelled texts.
  - Exploratory, not registered: fusion gains when the two components are close (Spearman −0.46 between their gap and fusion's gain). Across the 27 panels it averages 0.696 against 0.672 for W, 0.600 for E and 0.704 for picking the better one with hindsight.
  - Caveats for T11:
    - the encoder recipe was not tuned;
    - distillation fails on Banking77 (77 classes);
    - two of the three T11 tests passed exactly at the threshold.

**Error analysis** (`reports/error_analysis.md`, descriptive):
- **Coverage explains distillation.** At zero labels the written model is near chance on test texts that contain none of its written terms: AG News 0.24, DBpedia 0.12, SST-2 0.50. The BERT student is not: 0.76, 0.86 and 0.78. The student generalises beyond the 2,000-word vocabulary, which fits T11c. On Banking77 every text is covered and the student is worse everywhere, so its failure there is a training problem, not coverage.
- **Who is right when they disagree.** With 16 labels the written model is right in most disagreements on VSFC (67% vs 24%), DBpedia (75% vs 15%) and Banking77 (58% vs 2%). With 64 labels the encoder wins most of them on AG News, SST-2, ViOCD and DBpedia, which is the T9 crossover seen text by text.
- **Wrong priors, measured.**
  - VI SMS: all 6 writes push `<url>` toward spam (957 ham vs 420 spam training messages contain a link), and also `truy cập` (269 ham / 7 spam), `tài khoản` and `lh <number>`.
  - ViOCD: `đầy đủ` and `hay` are pushed toward non-complaint by all 6 writes but lean toward complaint in the labels. This looks like a review template in the data.
  - SST-2: no term is wrong in 3 or more writes.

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
  - prior-regularisation experiment;
  - ~~PhoBERT / DistilBERT few-shot~~ (T9), ~~written model + encoder hybrids~~ (T10) and ~~distillation~~ (T11): done;
  - ~~shuffled-write teacher control for T11~~ (T12), ~~keyword-rule baseline~~ (T13), ~~error analysis~~ (`reports/error_analysis.md`), ~~Gradio demo~~ (`app/demo.py`): done;
  - fresh post-registration news set (R2) and prospective SMS collection (R1);
  - tokenisation and robustness ablations.
- **Email the lecturer** to confirm Hướng 1, the topic, and that "3/12" means 3 December: draft in `docs/email_lecturer.md`, to be sent by a team member.
