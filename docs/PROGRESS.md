# Progress: 20 Nov 2026 (overnight run)

The Nov 20–22 setup is done, and so are the Nov 23–27 pilot, the 24 LLM writes and the full main grid. Everything ran locally: the bag-of-words (BoW) grids on CPU with 4 workers; no GPU was needed so far.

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
   - At zero labels, Opus is ahead on the English sets (AG News 0.76 vs 0.74, SST-2 0.70 vs 0.67).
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

## Process notes

- **Writes:**
  - Each write ran in a fresh agent whose only tool call was one read of `writes/<dataset>/prompt.md`, checked in every transcript.
  - Two Opus SST-2 replies added extra JSON keys (`"_"`, `"name2"`). They were rejected by the schema, kept with the reason, and redone as `opus_4` and `opus_5`.
- **Tuning:**
  - Round 1 put every winner on the edge of its grid, so the grids were widened once.
  - Logistic regression needed `class_weight="balanced"`: without it, it predicts only the majority class at 16–64 labels.
- **The crash on Nov 20 was ours.** Two scripts started 20 worker processes each, and each worker loads CUDA DLLs. All grids are now capped at 4 workers (`WARMDRAFT_WORKERS`).

## Open items

- **Longer-training check:** done (above).
- **Fresh SMS set** (member A, from today): at least 100 messages, two annotators, κ.
- **Tier 2/3 work still to do:**
  - ~~pseudo-label baseline at equal API cost~~ and ~~the LLM classifying directly~~: done (above);
  - prior-regularisation experiment;
  - PhoBERT / DistilBERT few-shot (GPU);
  - tokenisation and robustness ablations;
  - error analysis;
  - Gradio demo.
- **Email the lecturer** to confirm Hướng 1, the topic, and that "3/12" means 3 December.
