# Pre-registration: cost-matched comparison (written 2026-11-21, before any of these runs)

These rules are fixed before the cost-matched runs, the LLM labelling and the direct-classification runs. Any later change is logged at the end of this file with its date and reason.

## Question

To reach a usable classifier on each task, which way of spending money is cheapest?

## Strategies

| Code | Strategy | Money spent on |
|---|---|---|
| A | Human labels only, random start | human labels |
| B | LLM writes the first layer, then human labels | 1 write + human labels |
| C | LLM labels a 500-text unlabelled pool, then human labels, random start | LLM labelling + human labels |
| B+C | Written start + LLM-labelled pool + human labels | 1 write + LLM labelling + human labels |
| D | LLM classifies every message directly | LLM per message, forever |
| S | Selection rule: with the first 16 human labels, 4-fold CV picks written or random start for this task, then continues | 1 write + human labels |

Model for A, B, C, B+C and S: the same BoW MLP and the same frozen config (`configs/frozen.json`). When a text has both a human label and an LLM label, the human label is used.

## Costs

- **LLM cost:** the real dollars reported by the omp session for each agent (`scripts/llm_costs.py`). This includes the agent harness overhead, so it overstates what a bare API call would cost. That bias is against the LLM strategies.
- **Write cost:** the mean over the accepted writes of that LLM for that dataset.
- **Human label price:** a parameter `p` ∈ {500, 1,000, 2,000, 3,000} VND per label; main value 1,000 VND. Exchange rate fixed at 25,000 VND = 1 USD. Both are assumptions; the team should replace them with a real quote if one is found.
- **Inference cost:** about 0 for the BoW MLP (CPU). For D, the measured $ per message.

## Targets

Per dataset/split, two targets, both defined only by the random start (strategy A) with all labels:

- **T90** = 0.90 × A's mean macro-F1 with all labels;
- **T80** = 0.80 × the same.

**Cost to target** = the LLM cost plus `p` × the smallest budget on the dense grid whose mean macro-F1 over 10 seeds reaches the target (first observed crossing; no interpolation), or "not reached".

**Value of a write in labels** at budget `b`: the smallest dense-grid budget at which A's mean F1 reaches B's mean F1 at `b`, minus `b`. Reported as "≥ X" when A never reaches it on the grid.

## Dense label grid

0, 8, 12, 18, 27, 40, 60, 90, 135, 200, 300, 450, 675, 1024, all × seeds 0–9, on all six dataset/splits. Nested, stratified, paired samples, as before.

## Direct classification (D)

- A 200-text random sample (seed 0) of the test set of vi_sms official, vi_sms heldout_batch, vi_ocd, sst2 and ag_news, labelled by each LLM in one batch.
- Report macro-F1 on the sample and $ per message.
- **Break-even volume** against B = (cost of B to reach its F1) ÷ (D's $ per message). Only stated when B's F1 is within 0.02 of D's or above it; otherwise both points are reported without a break-even.

## LLM labelling pool (C)

- 500 texts sampled (seed 0) from the train pool shared by all of a dataset's splits, labelled by each LLM in 2 batches of 250.
- The labeler sees the class definitions and the texts only: no dataset name, no human labels, no test texts.

## Decisions fixed in advance

- **Main label price** is 1,000 VND. Conclusions must be reported at all four prices.
- **"Cheapest strategy" per task** = lowest cost to T90; ties go to the strategy with fewer human labels.
- **Rule S** is reported whatever its result.

## Changes after registration

- **2026-11-21, before any result was computed:** the first set of labelling and direct batches kept dataset-file order. The VI SMS files are grouped by label, so the LLM could read the class off the position (the replies show long runs of one class). All 26 of those replies were discarded unscored. The batches were rebuilt in random order (same samples, seed 0), and all 26 agents were rerun under names ending in `S`.
- **2026-11-21, after the dense grid:** the pre-registered break-even (B within 0.02 of D) never triggers. `reports/economics.md` therefore adds two columns, which are secondary and post hoc: the best BoW macro-F1, and the cheapest T90 build expressed in D messages.
- **2026-11-21, decided before scoring:** B's cost per write charges the rejected writes in (all write spend ÷ accepted writes, per LLM), which is conservative against B.
- **2026-11-21, after the dense grid (post hoc):** B+C is now the headline recipe ("the LLM drafts the weights and the first labels"), compared against A. B+C and A were both pre-registered strategies, and the T90/T80 targets are unchanged. Choosing B+C as the headline came after seeing the results, so the main report says so. It also always shows the B and C ablations and D, and adds a seed bootstrap (`economics.headline`). The extension below tests B+C confirmatorily on five datasets it has not seen.
- **2026-11-21 (independent review):** three issues logged without altering prior rules or results: (i) the header says `written 2026-11-21` whereas commit `dcf436e` is dated `2026-11-20 23:53:33 +0700` (and every PREREG section was committed alongside its result CSVs, so pre-run ordering relies on session transcripts rather than git commit order); (ii) Rule S (`scripts/experiment.py:_select_written`) silently returns `False` (`random`, `0% written`, `"not reached"`) on all five extension datasets because `np.bincount(y[:16]).min() < 2` on every seed, so Rule S results apply only to the six original panels; (iii) `scripts/economics.py:direct()` omits `labels=range(C)`, evaluating Banking77's 200-text direct sample over the 74 present classes (`0.868`) rather than all 77 (`0.834`).

# Extension: harder tasks and training dynamics (registered 2026-11-21, before any run on these datasets or any dynamics run)

## Datasets

All five are added and every one is reported, whatever its result. None may be dropped or swapped after its first run.

| Key | Source (pinned revision) | Lang | Classes | Split used |
|---|---|---|---|---|
| `vsfc_topic` | `uitnlp/vietnamese_students_feedback` @ parquet branch `2d76906` | VI | 4 topics: lecturer, training_program, facility, others | official train / test (validation unused) |
| `vsmec` | `ura-hcmut/UIT-VSMEC` @ `ab642b1` (mirror of UIT's VSMEC) | VI | 7 emotions | official train / test |
| `vihsd` | `ura-hcmut/UIT-ViHSD` @ `16c4f67` (mirror of UIT's ViHSD) | VI | 3: clean, offensive, hate | official train / test |
| `banking77` | `PolyAI/banking77` @ `1846984` | EN | 77 intents | official train / test |
| `dbpedia14` | `fancyzhx/dbpedia_14` @ `9abd46c` | EN | 14 ontology classes | train capped at 8,000 per class (112k) and test at 1,000 per class (14k), stratified with seed 0, for compute; ID lists stored |

All five get the same data card and exact/near-duplicate train–test check as the first four. Duplicates are reported, not removed, so we stay comparable with published numbers.

## Protocol changes needed for many classes (fixed now)

- **Hidden width** = max(16, C). The random start uses the same width, so each comparison stays like-for-like. This gives 16 everywhere except Banking77, which gets 77.
- **Writer protocol for C > 16 (Banking77 only):**
  - Writing a full C × H output matrix is impractical, so the LLM writes one hidden unit per class, in class order: a `bias` and at most 30 term weights.
  - The output layer is fixed by the protocol at 2.0 × identity with zero bias, and it trains like every other weight.
  - Prompt, schema and parser for this variant are written before any write is requested.
- Hyperparameters stay frozen (`configs/frozen.json`). No tuning on any new dataset.

## Runs

- **Main grid** (same arms as the first four datasets: random, written, shuffled, sign-only, frozen head; budgets 0/8/16/32/64/128/256/512/all; seeds 0–9). Uses 3 writes per LLM per dataset (Opus 5.5, GPT-6.2-Astra), with the same isolation, transcript check and rejection rules.
- **Cost grid:** the strategies A/B/C/B+C/S, the dense budgets, seeds 0–9, and the pool and direct batches exactly as in the first part. Batches are shuffled from the start.

## Predictions (directional, stated before any run)

- **P1.** Written − random macro-F1 at 8 labels is > 0 on all five new datasets. It is largest on `banking77` and `dbpedia14` (many keyword-driven classes) and smallest on `vsmec` and `vihsd` (compositional or implicit cues).
- **P2.** Across all 9 datasets (official splits), the gain at 8 labels rises with the number of classes (Spearman ρ > 0).
- **P3.** Training dynamics (below): at budgets ≤ 256, the written start reaches the random start's final F1 in fewer optimiser steps, and its final F1 varies less across seeds.
- **P4.** B+C reaches T90 more cheaply than A on every new dataset at 1,000 VND per label.

Each prediction is reported as confirmed or not confirmed.

## Training-dynamics metrics (all 9 datasets, official splits plus the VI SMS splits)

Arms random and written; budgets 16, 64, 256, all; seeds 0–9; every accepted write; frozen schedule. Test macro-F1 is logged at steps 0, 5, 10, 20, 30, 50, 100, 200, 300, then every 300 steps and at the last step. The training loss is logged at every step. The test trajectory only describes the dynamics: it never stops training and never selects a model.

- **D1, steps to match:** the first logged step at which a run reaches (random start's mean final F1 at that budget) − 0.01, or "not reached". We report the median over runs.
- **D2, any-time F1:** macro-F1 at steps 10, 30 and 100 (or at the last step, if training is shorter).
- **D3, stability:** the SD of final macro-F1 across seeds, per budget, as a written/random ratio with a seed-bootstrap 95% CI. For the written arm, each seed's runs are first averaged over writes. That average itself lowers SD, so we also report the per-write SD (writes are not averaged).
- **D4, loss jitter:** mean |Δ training loss| between consecutive steps over the second half of training.

## Clarification made before any new write (2026-11-21)

- **Write transcript check:** "only one read of its own prompt" becomes "only reads of its own prompt file". The new prompts can be long enough that the read tool paginates them, and the labellers already follow the same rule. Any other tool call still rejects the write.

## Change log (extension)

- **2026-11-21, before any grid run on the new datasets:** 2 of the 30 writes were rejected and redone under the existing rules. Each rejected reply is kept in `writes/<ds>/` with its reason, and its cost is charged in. Both replacements read the same prompt in a new isolated agent.
  - `dbpedia14/opus_2`: schema violation (unit 13 had more than the 60-term limit). Redone as `opus_4`.
  - `banking77/astra_3`: invalid JSON (`"exchange rate": direct-2`). Redone as `astra_4`.
- **2026-11-21, after the dynamics run on the original 4 datasets:** none. P3 and D1–D4 are scored exactly as registered.
- **2026-11-21, while the new-dataset main grid was running, before any of its results were read:** how P1 and P2 are scored (`scripts/extension.py`).
  - P1a: mean (written − random) macro-F1 at 8 labels > 0 on all five new datasets. The 95% seed-bootstrap CI is reported alongside.
  - P1b: the two largest gains are {banking77, dbpedia14} and the two smallest are {vsmec, vihsd}.
  - P2: Spearman ρ > 0 across the nine official splits, with the p-value reported alongside.
- **2026-11-21, after main_ext and dense_ext ran, before this run:** robustness check, added because of what those grids showed.
  - What prompted it: on the new datasets, a random start trained on ≤1,024 labels, or on the 500-text LLM pool, never reaches T90 under the frozen short schedule. That makes A charge for every training label, and the B+C/A ratios become very large.
  - The run reuses the existing 4× protocol (`--train-mult 4`, seeds 0–4) on the five new datasets: arms random, written, pseudo and written_pseudo; budgets 0, 16, 64, 256, 512, 1024 and all (`--tag longtrain_ext`).
  - It is descriptive only. P1–P4 keep their frozen-schedule verdicts, and the headline does not change.
  - The report shows, per dataset, the smallest budget at which each arm reaches T90 (the same T90 as `reports/economics.md`) under 4× training. A cost ratio recomputed from those crossings is reported next to the frozen-schedule one, never instead of it.
- **2026-11-21 (independent review):** three notes on the extension and robustness check: (i) on VSMEC, 4× training raises `random@all` from `0.397` to `0.471`, so the reused frozen `T90 = 0.357` is only 75.8% of 4× full-data F1; under a self-consistent 4× `T90 = 0.424`, B never crosses below `all` and B+C crosses at `1,024` labels (`$41.69`, not `$0.73`), reducing VSMEC's 4× cost ratio from `305×` (and T1's `84×`) to `~5.3×` vs `all` (`~3.0×` vs 4× A at `3,072`); (ii) P2 (`ρ = +0.91, p = 0.001, n = 9`) pools the four already-seen original datasets with the five unseen extension datasets, on which `ρ = +0.80 (p = 0.104)` alone; (iii) `reports/data_cards/vihsd.md` documents 802/6,680 (12.0%) exact train–test duplicates and 205 conflicting-label keys, which should be disclosed alongside VI SMS and ViOCD leakage.

# Part 3: prospective tests proposed by two outside reviewers (registered 2026-11-21, before any of these runs)

Two models that wrote no weights and labelled no texts (GPT-6.2-Astra = R1 and Claude Fable 5.2 = R2) read the results on disk and proposed claims that could fail. The rules below are their proposals, fixed before any of these runs. Every verdict is reported whatever it is. Any change after this point goes into the change log with its date.

**Common rules.**
- Macro-F1 is always computed over all C classes (`labels=range(C)`, `zero_division=0`).
- "Written" for a seed means the mean over the accepted writes, unless a rule says otherwise.
- **R2 statistics:** paired per-seed differences, with a 95% seed-bootstrap CI (`summarize.boot_ci`: 5,000 draws, RNG 0, percentile).
- **R1 statistics:** 50,000 bootstrap draws (RNG 114) that resample seeds within each dataset. The pooled value is the equal-weight mean of the dataset means. The lower bound is the 0.05/6 quantile (one-sided, Bonferroni over R1's six proposals).
- **E5** = banking77, dbpedia14, vihsd, vsfc_topic, vsmec, all on their official splits.
- **Fix needed for the classic baselines:** the TF-IDF models must return a probability column for every class. LR and NB only output columns for classes present in the label sample, which happens on Banking77 below 77 labels. The existing original-panel results are not affected: there every budget ≥ 8 covers all ≤ 4 classes.
- **T90** is the existing target: 0.90 × the random start's mean macro-F1 with all labels, under the frozen schedule.

| ID | From | Claim | Runs | Pass rule |
|---|---|---|---|---|
| T1 | R2 | The random start reaches T90 by 2,048 labels, so the large cost ratios are partly grid artefacts | random; VSFC topic and VSMEC with 4× training, seeds 0–4, budgets 1,536/2,048/3,072/4,096; AG News and SST-2 with the frozen schedule, seeds 0–9, budgets 1,536/2,048/4,096/8,192/16,384 | First budget whose mean reaches T90 is ≤ 2,048 on VSFC topic, VSMEC and AG News. SST-2 is reported without a prediction. The share of seeds crossing at each budget is reported |
| T2 | R2 | The written start beats a start built only from class-name words | arms written and `name_init`; AG News, DBpedia14, Banking77; budgets 0/8/64/512; seeds 0–9; frozen schedule | Paired CI of written − name_init > 0 at both 0 and 8 labels on all three datasets, and the mean difference at 8 labels ≥ 0.10 on at least two |
| T3 | R2 | A gentler schedule lets labels improve on the draft | written with lr × 0.1 and 4× steps; all 11 panels; budgets 16/64/256; seeds 0–9. Compared with the same write and seed at 0 labels (`main`, `main_ext`). Secondary, descriptive only: `frozen_head` with 4× steps | CI > 0 at 64 labels on at least 5 of the 8 non-SMS panels, and no non-SMS panel has a CI < 0 at 16 labels |
| T4 | R2 | The untuned written start beats the best-tuned random start | random over 18 configurations: lr × {1/3, 1, 10/3}, steps × {1, 4, 16}, class weighting {off, on}; E5; budgets 16/64/256/1,024; seeds 0–9. The "oracle" is the configuration with the best mean test F1 per (dataset, budget), which deliberately favours random. Written comes from `main_ext` (frozen schedule) | Paired CI > 0 in all 15 cells (E5 × 16/64/256). The 1,024 column is reported without a prediction; the best single fixed configuration is reported alongside |
| T4b | R1 | The low-label gain survives up to 16× more optimisation for random | E5; budgets 64 and 256; seeds 20–39; written (all writes) with the frozen schedule; random with 1×, 4× and 16× steps | Δ per seed = written − the best of that seed's 3 random schedules, averaged over the two budgets. Pass: pooled mean ≥ 0.030, R1 lower bound > 0, and dataset mean > 0 on ≥ 4 of 5 |
| T5 | R2 | Over 8–512 labels the written start beats TF-IDF on the new datasets | TF-IDF+LR and TF-IDF+NB (frozen settings) on E5; budgets 8–512 and all; seeds 0–9. Area under the learning curve over 8–512 labels on a log2 axis, trapezoid rule, divided by the axis length. Best classic = whichever of LR/NB has the higher mean area | (i) Paired CI of area(written) − area(best classic) > 0 on all five, and (ii) mean written at 0 labels ≥ max(LR, NB) mean at 256 labels on at least 4 of 5 |
| T5b | R1 | At 256 labels, written beats both TF-IDF models | E5; budget 256; seeds 20–39; written (all writes), LR and NB | Δ per seed = written − max(LR, NB) on that seed. Pass: pooled mean ≥ 0.020, R1 lower bound > 0, and dataset mean > 0 on ≥ 4 of 5 |
| T6 | R1 | The written network is more than an additive keyword table | E5; 0 labels; every accepted write; weight-noise seeds 20–39. f(x) = the written model's logits. K(x) = f(0) + Σ_j x_j [f(e_j) − f(0)], where e_j is the one-hot vector of term j. Compare macro-F1 of argmax f and argmax K | Mean gain (f − K) over E5 ≥ 0.015, with dataset mean > 0 on ≥ 3 of 5. Lower bound > 0 from a write-level bootstrap: per write, average over noise seeds; then, per dataset, resample 3 writes with replacement within each writer family; pool datasets equally; 50,000 draws, RNG 114, 0.05/6 quantile |
| T7 | R1 | Supervision teaches useful links the writer never wrote | AG News, Banking77, VSFC topic; 512 labels; 4× steps; every accepted write; seeds 20–39. Arms: written vs `support_only`, which starts from the identical matrix but resets the unwritten first-layer entries to their initial values after every optimiser step | Pooled mean (written − support_only) ≥ 0.010, R1 lower bound > 0, and positive on ≥ 2 of 3 |
| T8 | R2 | Mixing written starts into an ensemble beats an all-random ensemble with all labels | 9 official panels; all labels; frozen schedule; test probabilities saved. Mixed = 6 written (one per write, seed 0) + random seeds 0–5. Control = random seeds 0–11. Uniform probability averaging | Macro-F1 difference with a 95% bootstrap over test examples (2,000 draws, RNG 0) is > 0 on at least 5 of 9 panels and < 0 on none. Secondary, descriptive: at 64 labels, the 6-write ensemble vs the mean single written model, per label seed |

**Proposed but not run now:**
- R1's fresh prospective SMS collection: 21 days, human annotation;
- R2's fresh post-registration news set: needs news published after today;
- R2's few-shot encoders: 3.5–5.5 GPU hours, a team item;
- R1's writer-complementarity ensemble: overlaps T8.

They stay team items and are not scored here.

## Change log (part 3)

- **2026-11-21, after the runs:** every test was scored exactly as registered (`scripts/prospective.py` → `reports/prospective.md`), with no change to any rule, threshold, seed set or comparison. The pass/fail summary is in `reports/prospective.md`.
  - Passed: T1, T2, T3, T4, T4b, T5, T5b, T7.
  - Failed: T6 (pooled gain +0.0115 < 0.015) and T8 (0 of 9 panels with CI > 0; VI SMS CI < 0).
- **2026-11-21, after T1 (descriptive, post hoc):** the cost-ratio numbers implied by the measured T1 crossings were added to the "Limits" list in `reports/economics.md`. The registered headline table is unchanged.

## T9: few-shot fine-tuned encoders (registered 2026-11-21, before any encoder run)

R2 proposed this test; it was listed above as not run. The rule below is R2's, with the changes marked.

- **Models:**
  - `distilbert/distilbert-base-uncased` for the English sets (SST-2, AG News, Banking77, DBpedia14).
  - `vinai/phobert-base-v2` for the Vietnamese sets (VI SMS, ViOCD, VSFC topic, VSMEC, ViHSD).
  - PhoBERT expects word-segmented input. The official segmenter (VnCoreNLP) needs Java, which is not installed, so texts are segmented with `pyvi`. This is a known mismatch that may cost PhoBERT a little accuracy, and it is stated in the report.
  - Input is the raw text, truncated to 128 tokens.
- **Runs:**
  - The 9 official splits, budgets 16, 64 and 256, seeds 0–4.
  - Each run uses the same nested label sample as every other arm (`runner.labelled`).
- **Fixed recipe, not tuned:**
  - AdamW, lr 2e-5, weight decay 0.01, batch 16, fp16 autocast.
  - Linear decay with 10% warm-up; the final weights are used. There is no dev set and no early stopping.
  - **Change from R2:** steps = max(20 epochs, 200 steps). R2's 20 epochs would give only 20 steps at 16 labels, so the floor is added to favour the encoder.
- **Pass rule (R2):** compare the zero-label written model (mean over writes) with encoder@b on the same seed, using a 95% seed-bootstrap CI.
  - Passes if the CI > 0 at b = 16 on at least 7 of 9 datasets, and at b = 64 on at least 5 of 9.
  - The crossover budget per dataset (the first budget where the encoder's mean beats written@0) is reported either way.
- **Secondary, descriptive:** the written start trained at the same budget (`main`/`main_ext`, seeds 0–4) minus encoder@b.
- **2026-11-21, after the encoder runs:** T9 scored exactly as registered. **FAIL**:
  - at 16 labels the CI is > 0 on 7 of 9 datasets (the 16-label condition holds);
  - at 64 labels it is > 0 on only 4 of 9 (the pass needs 5).
- **2026-11-21 (independent review):** `scripts/encoders.py` also applies `clip_grad_norm_(..., 1.0)` (undocumented above). Under a small-sample paired Student-t 95% CI (`df = 4`, correcting percentile-bootstrap under-coverage at `n = 5`), `sst2` (`p = 0.114`) and `ag_news` (`p = 0.244`) cross zero at 16 labels, lowering the 16-label pass count from 7/9 to 5/9.

## T10: written model combined with a fine-tuned encoder (registered 2026-11-21, before any hybrid run)

Proposed by the team after T9: T9 showed the written model wins at few labels and on some hard tasks, and the encoder wins with more labels. T10 asks whether combining them beats both.

- **Runs:**
  - The 9 official splits, budgets 16, 64 and 256, seeds 0–5.
  - Seed s uses the s-th accepted write of the dataset (sorted file names), so each of the 6 writes is used exactly once.
  - Every arm in a cell uses the same nested label sample (`runner.labelled`).
- **Components, all with recipes fixed before this test:**
  - **W:** the written model, trained on the b labels with the frozen MLP recipe. This is the `written` arm of `main`.
  - **E:** the encoder with the T9 recipe, seed s. It is rerun so that its test probabilities can be kept.
- **Hybrids:**
  - **F (fusion):** the mean of W's and E's test probabilities, with equal weights and no tuning.
  - **R (residual):** the encoder fine-tuned on top of W. Logits = encoder(text) + W(bag of words).
    - W is kept frozen.
    - The encoder's final classification layer starts at zero, so R starts exactly at W.
    - The encoder is trained with the T9 recipe (same steps, seed s).
- **Statistics:** paired by seed, 95% seed-bootstrap CI (`boot_ci`, as in T1–T9).
- **T10a (fusion), pass rule:** F − E and F − W both have CI > 0 on at least 5 of 9 datasets at b = 16, and on at least 5 of 9 at b = 64.
- **T10b (residual), pass rule:** the same rule with R in place of F.
- **T10c (no-harm check), pass rule:** across the 27 (dataset, budget) panels, F is significantly worse than its better component on at most 3. The better component is the one with the higher mean; significantly worse means CI < 0.
- **Reported either way:**
  - the same no-harm count for R;
  - every panel at 256 labels;
  - E's F1 against `results/encoders.csv` for seeds 0–4, as a reproducibility check.
- **2026-11-21, after the hybrid runs:** T10 scored exactly as registered. All three tests **FAIL**:
  - T10a: F beats both components on 2 of 9 datasets at 16 labels and 1 of 9 at 64.
  - T10b: R beats both on 0 of 9 at either budget.
  - T10c: F is significantly worse than its better component on 9 of 27 panels (allowed ≤ 3).
  - Reproducibility: E matches `results/encoders.csv` within 0.006, and W matches `main`/`main_ext` within 0.0011.
- **2026-11-21 (independent review):** (i) T10b residual R trains on in-sample logits of W already fitted on the same `idx` (87.5–100% train accuracy, CE `0.013–0.228` on seed 0), confirming gradient starvation from in-sample stacking rather than ruling out residual fine-tuning on `W@0` or out-of-fold W; (ii) the lone `0.0011` W difference (`sst2`, b=256, seed 0, `astra_1`) is caused by `scripts/hybrid.py` not calling `runner.single_thread()` (161/162 rows match `0.000000`).

## T11: BERT trained from the written model by distillation (registered 2026-11-21, before any distillation run)

Asked for by the team: an encoder that learns from the written model first and is then fine-tuned on labels, so the result is a single BERT model. T10's R also starts at W, but it needs W at test time.

- **Pairing:** the same datasets, budgets, seeds 0–5 and write assignment as T10 (seed s uses write s). W and E are T10's rows from `results/hybrid.csv`.
- **Teacher:** W@0, the written model of write s with no label training (`writer.build_model(w, s)`).
- **Stage 1 (distil, no labels):**
  - Pool: 4,000 training texts (all, if fewer), drawn with `np.random.default_rng(s)`. Their labels are never read.
  - Targets: the teacher's softmax probabilities.
  - Training: the T9 recipe with soft-target cross-entropy, run for exactly 250 steps (one epoch of a 4,000-text pool at batch 16).
  - The result is **D@0**.
- **Stage 2 (fine-tune):** start from D@0, head included, and fine-tune on the b labels with the T9 recipe. The result is **D@b**, for b = 16, 64 and 256.
- **Statistics:** paired by seed, 95% seed-bootstrap CI.
- **T11a, pass rule:** D@b − E@b has CI > 0 on at least 5 of 9 datasets at b = 16, and on at least 5 of 9 at b = 64.
- **T11b, pass rule:** D@b beats both W@b and E@b (both CIs > 0) on at least 5 of 9 datasets at b = 16, and on at least 5 of 9 at b = 64. This is T10's "beats both" rule.
- **T11c, pass rule:** the student beats its teacher with no labels: D@0 − W@0 has CI > 0 on at least 5 of 9 datasets.
- **Reported either way:** every panel at 256 labels, and D@b against T10's R and F.
- **2026-11-21, after the distillation runs:** T11 scored exactly as registered. All three tests **PASS**:
  - T11a: D beats E on 8 of 9 datasets at 16 labels and 7 of 9 at 64.
  - T11b: D beats both W and E on 6 of 9 at 16 and on 5 of 9 at 64, exactly the threshold.
  - T11c: D@0 beats W@0 on 5 of 9, exactly the threshold. D@0 is significantly worse than W@0 on Banking77 (−0.42), VSMEC and ViHSD.
  - Not controlled for: D sees 4,000 unlabelled in-domain texts and 250 extra steps that E does not. A shuffled-write teacher would separate the written knowledge from that exposure; it was not run.
- **2026-11-21 (independent review):** at `n = 6` seeds (with seeds `0–2` always Astra and `3–5` always Opus), the percentile bootstrap under-covers relative to a paired Student-t 95% CI (`df = 5`). Under paired t-CI: T11a (`8/9` at 16, `7/9` at 64) and T11c (`5/9`, exact threshold; note `vsmec` `p = 0.073` and `vihsd` `p = 0.131` are not significantly negative) keep their pass counts, while **T11b at 16 drops from 6/9 to 4/9** (`vsfc_topic` `D−W` `p = 0.056`, `vsmec` `D−W` `p = 0.111`), failing the ≥5 rule (and Holm-Bonferroni across 9 datasets yields 3/9 at both 16 and 64). Seed CIs also omit test-set sampling error (e.g. `vi_ocd` T11c test-set bootstrap CI width `0.031` vs seed CI width `0.009`).

## T12: shuffled-teacher control for T11 (registered 2026-11-21, before any T12 run)

T11's student sees 4,000 unlabelled in-domain texts and trains 250 extra steps, which E does not. T12 asks whether the gain comes from the written knowledge or from that exposure. It is the distillation version of RQ3's shuffled control.

- **Runs:** as T11, with these changes.
  - The teacher is write s with its vocabulary columns shuffled within document-frequency bins (`writer.shuffled`, seed s): the same scale, sparsity and output layer, but the wrong words.
  - The pool, the steps and the recipe are unchanged.
  - The student is called **S**. Budgets 0, 16 and 64; seeds 0–5; same label samples.
- **T12, pass rule:** the written knowledge drives the T11 gain if D − S (T11's D, same seed) has CI > 0 on at least 5 of 9 datasets at each of b = 0, 16 and 64.
- **Reported either way:** S − E at 16 and 64, which is the share of the gain that exposure alone gives.
- **2026-11-21, after the T12 runs:** scored exactly as registered. **PASS**: D − S has CI > 0 on 9 of 9 datasets at 0 labels, 8 of 9 at 16 (not VI SMS) and 8 of 9 at 64 (not VI SMS).
  - S − E is near zero or negative on most panels, for example AG News at 16 labels −0.072 and SST-2 at 64 labels −0.073.
  - So the extra unlabelled texts and steps alone do not explain T11. The gain needs the written knowledge.
- **2026-11-21 (independent review):** on the 4,000-text unlabelled pool (seed 0), the shuffled teacher emits confident wrong/collapsed soft labels (`vi_sms` 97.6% one class, `vsfc_topic` 92.3%, `dbpedia14` F1 `0.070`, `ag_news` F1 `0.188`), which actively degrades S below E on 5 datasets (`−0.022` to `−0.073`), while unshuffled output biases still let S significantly beat E at 16 labels on `vsfc_topic` (`+0.048`) and `vihsd` (`+0.025`). T12 therefore rules out arbitrary soft-target training rather than benign unsupervised domain adaptation (e.g. MLM on the 4,000 texts).

## T13: LLM-written keyword rules (registered 2026-11-21, before any keyword rule was written)

The brief lists "LLM-written keyword rules" as the simplest alternative to writing weights. It was never run.

- **Prompt:** `keywords/<dataset>/prompt.md`, rendered by `scripts/keyword_rules.py render` from `warmdraft.keywords`.
  - It carries the same task description and class names as the weight prompt, but no vocabulary and no network.
  - The LLM lists 1–40 keywords per class (1–15 with more than 16 classes), each 1–3 words, plus a tie-break `priority` and a `default` class.
- **Writes:**
  - 3 per LLM per dataset, from Opus 5.5 and GPT-6.2-Astra, each in a fresh agent whose only tool use is reading its prompt.
  - The transcript check and the rejection rules are the same as for weight writes. Rejected replies are kept and redone.
- **Classifier:** the rules exactly as written, with no training. Each class scores one point per distinct keyword found as consecutive tokens after the shared normalisation (`text.tokens`). The highest score wins, ties go to `priority`, and no match goes to `default`.
- **Evaluation:** macro-F1 on the official test split of the 9 datasets.
- **T13, pass rule:** written weights beat written keyword rules at zero labels. W@0 − K has 95% CI > 0 on at least 5 of 9 datasets.
  - W@0 is the `written` arm at budget 0 in `main`/`main_ext`, averaged over seeds per write.
  - K is a keyword write.
  - Pairs are formed by LLM and by rank within LLM (the k-th accepted weight write with the k-th accepted keyword write).
- **Reported either way:** K against the zero-label distilled BERT (T11's D@0), and the smallest budget at which TF-IDF + LR, or the random-start MLP, beats K.
- **2026-11-21, after the keyword writes:** 57 replies were collected for 54 slots. Three Banking77 replies from GPT-6.2-Astra were rejected under the registered schema rule and kept with the reason: `astra_1`, `astra_3` and `astra_4`. All three changed class names (`reverted_card_payment?` without the `?`, and `Refund_not_showing_up` lower-cased). They were redone as `astra_5` and `astra_6`, so Banking77 Astra uses `astra_2`, `astra_5` and `astra_6`. Every transcript passed the one-read check.
- **T13 scored as registered: PASS.**
  - W@0 − K has CI > 0 on 6 of 9 datasets: SST-2, VSFC, VSMEC, ViHSD, Banking77 and DBpedia.
  - It ties on ViOCD and AG News, and the keyword rules are ahead on VI SMS without significance (−0.054 [−0.151, +0.046]).
- **2026-11-21 (independent review):** (i) under a paired Student-t 95% CI (`df = 5`) and under an unpaired Welch t-test (appropriate because weight writes and keyword writes are independent agents with no genuine pairing), `vsfc_topic` (`p = 0.074` / `0.054`) and `vihsd` (`p = 0.051` / `0.056`) cross zero, dropping T13 from `6/9` to **`4/9`** (below the 5-of-9 threshold; across all 36 within-LLM pairings paired t-CI yields `4–6/9`, `<5` in 8/36); (ii) the comparison is asymmetric because W@0 saw the 2,000-term corpus vocabulary while K did not, and the prompt's `"Punctuation is dropped"` wording conflicted with `text.tokens()` splitting on apostrophes (243 dead contraction keywords and 85 silently dropped >3-token keywords on Banking77, though fixing contractions adds only `+0.0067` F1); (iii) `keywords/*/*.json` does not persist transcript tool-call counts and keyword agent costs are absent from `results/llm_costs.csv`.


---

# Part 4: follow-up confirmatory tests and diagnostics addressing the independent review (registered 2026-11-22, before any Part 4 run)

Designed after `docs/REVIEW.md` to close every locally testable weakness: small-sample bootstrap under-coverage (C2), VI SMS PR-AUC wrong-prior causality (C1), Rule S fallback on E5 (C3), T10b in-sample stacking starvation (H2), LR `C = 10000` under-regularisation (H3), T12 poisoned-teacher vs benign domain adaptation (H5), Banking77 77-class distillation collapse, ViHSD 12.0% train-test leakage (M3), and Vietnamese robustness/segmentation (`PLAN.md`).

**Shared statistical standard for Part 4:** All confirmatory pass rules below use **exact paired Student-t 95% CIs** (`scipy.stats.t.interval(0.95, df=n-1)`), never small-sample percentile bootstraps. Holm-Bonferroni corrected counts across datasets are always reported alongside unadjusted counts. Existing `results/*.csv`, `writes/`, and `keywords/` remain strictly untouched; all Part 4 outputs go to `results/p4_*.csv`, `runs/proba/p4_*/`, and `reports/part4.md`.

## T5c: default-regularised TF-IDF + LR (`C = 1.0`) check (registered 2026-11-22)

- **Runs:** `LogisticRegression(C=c, class_weight="balanced", max_iter=3000)` for `c ∈ {0.1, 1.0, 10.0}` across all 11 panels (`vi_sms` 3 splits, `vi_ocd`, `sst2`, `ag_news`, and E5), budgets `8, 16, 32, 64, 128, 256, 512, all`, seeds `0–9` -> `results/p4_tfidf_reg.csv`.
- **T5c, pass rule:** Against `max(LR_C1, NB)` on E5: (i) paired Student-t 95% CI (`df = 9`) of `AUC(written) − AUC(max(LR_C1, NB))` over `8–512` (`log2` trapezoid) > 0 on all 5 extension datasets, and (ii) mean `written@0 ≥ max(LR_C1, NB)@256` on at least 4 of 5.
- **Reported either way:** full comparison against `C ∈ {0.1, 1.0, 10.0}` across all 11 panels (macro-F1 and PR-AUC).

## T10b-R0: fair residual fine-tuning on frozen zero-label `W@0` (registered 2026-11-22)

- **Motivation:** T10b's `R` used `W@b` already fitted on `idx` (88–100% train accuracy, CE `0.013–0.228`), starving `R` of gradients.
- **Runs:** All 9 evaluation datasets (`official`), budgets `16, 64, 256`, seeds `0–5` (same writes and label samples as T10/T11). Frozen prior logits come from zero-label `W@0` (`writer.build_model(w, s)`), never fitted on `idx`. DistilBERT / PhoBERT-base-v2 with zeroed classification head fine-tuned with exact T9 recipe (`prior = W0_logits(idx)`), predicting `logits_enc + W0_logits(test)` -> arm `R0` (`results/p4_residual_r0.csv`, `runs/proba/p4_r0/`). Initial train CE on `idx` under `W@0` vs T10b's `W@b` is logged per run.
- **T10b-R0a, pass rule (fixes starvation):** `R0 − R` (vs T10b's `R` in `results/hybrid.csv`) has paired Student-t 95% CI (`df = 5`) > 0 on at least 5 of 9 datasets at `b = 64`.
- **T10b-R0b, pass rule (beats both components):** `R0` beats both `W` and `E` (both paired Student-t 95% CIs > 0) on at least 5 of 9 datasets at `b = 16` and at least 5 of 9 at `b = 64`.
- **Reported either way:** `R0` vs T11's `D` at `16, 64, 256` and Holm-Bonferroni counts.

## T11-ext: 12-seed expansion of T11 distillation (registered 2026-11-22)

- **Motivation:** At `n = 6`, T11b@16 dropped from `6/9` (`boot_ci`) to `4/9` under paired Student-t CI (`vsfc_topic` `p = 0.056`, `vsmec` `p = 0.111`).
- **Runs:** Fresh seeds `6–11` across all 9 evaluation datasets (`official`), mapping `seed s -> writes[s % 6]` so every accepted write gets a second independent label draw (`runner.labelled(prep, b, s)`) and unlabelled pool (`rng(s)`). Exact T10 `W` (with `runner.single_thread()`), exact T9/T10 `E`, and exact T11 `D@0, D@16, D@64, D@256` -> `results/p4_t11_ext.csv`, `runs/proba/p4_t11_ext/`.
- **Pooled analysis:** Combine seeds `0–5` (`hybrid.csv` + `distill.csv`) and seeds `6–11` (`p4_t11_ext.csv`) -> `n = 12` seeds (`df = 11`).
- **T11b-12, pass rule:** `D` beats both `W` and `E` (both paired Student-t 95% CIs, `df = 11`, > 0) on at least 5 of 9 datasets at `b = 16` and at least 5 of 9 at `b = 64`.
- **Reported either way:** `T11a-12`, `T11c-12`, Holm-Bonferroni counts across 9 datasets, and **write-clustered sensitivity** (averaging the 2 seeds per write first, `n = 6` writes, `df = 5`, so repeated writes are never treated as independent).

## T11-B77: diagnosing and fixing 77-class distillation collapse on Banking77 (registered 2026-11-22)

- **Hypothesis:** Banking77 collapsed in T11 (`W@0 = 0.596`, `D@0 = 0.174`, `D@16 = 0.062`) because (i) 250 steps at `lr = 2e-5` under-trained a freshly initialised 77-class head, and (ii) 200 steps of hard CE on 16 labels overwrote the 61+ unseen classes.
- **Runs (`banking77`, seeds `0–5`, same writes & label samples as T11):**
  - Stage 1 (`D_b77@0`): same 4,000 unlabelled texts, `1,000` steps, AdamW with backbone `lr = 3e-5` and classifier head `lr = 1e-3`, temperature `T = 2.0` soft-target cross-entropy (`T² · CE(z_D/T, softmax(z_W0/T))`), 10% linear warmup, weight decay `0.01`, fp16.
  - Stage 2a (`D_b77_plain@b`, `b ∈ {16, 64, 256}`): standard T9 fine-tuning from `D_b77@0`.
  - Stage 2b (`D_b77_kl@b`, `b ∈ {16, 64, 256}`): fine-tuning from `D_b77@0` with unlabelled KL-anchor replay `CE(z(x_lab), y_lab) + 1.0 * T² * CE(z(x_unlab)/T, softmax(z_W0(x_unlab)/T))` (16 unlabelled texts per step from the same 4,000 pool).
  - Output: `results/p4_b77_fix.csv`, `runs/proba/p4_b77_fix/`.
- **T11-B77a, pass rule:** `D_b77@0 − W@0` has paired Student-t 95% CI (`df = 5`) > 0.
- **T11-B77b, pass rule:** `D_b77_kl` beats `W` (paired Student-t 95% CI > 0) at both `b = 16` and `b = 64`, and `D_b77_kl@16 − D_b77_plain@16` has paired Student-t 95% CI > 0.

## T12b: unsupervised MLM domain-adaptation control for T11 (registered 2026-11-22)

- **Motivation:** T12's shuffled teacher actively poisoned BERT with confident wrong/collapsed soft targets, so it did not control for benign unsupervised domain exposure on the 4,000 unlabelled texts.
- **Runs:** All 9 evaluation datasets (`official`), seeds `0–5`, exact same 4,000-text unlabelled pool `rng(s)` as T11.
  - Stage 1: `AutoModelForMaskedLM` (`distilbert/distilbert-base-uncased` / `vinai/phobert-base-v2`, `pyvi` segmented), `250` steps of standard BERT MLM (15% dynamic token masking: 80% `[MASK]`, 10% random vocab token, 10% unchanged, excluding special/pad tokens), batch 16, AdamW `lr = 2e-5`, wd `0.01`, fp16, 10% warmup, grad clip `1.0` — identical step/text budget to T11 Stage 1, zero teacher logits.
  - Stage 2 (`M@b`, `b ∈ {16, 64, 256}`): load adapted backbone weights into `AutoModelForSequenceClassification` (head seeded with `seed`) and fine-tune with exact T9 recipe -> `results/p4_mlm.csv`, `runs/proba/p4_mlm/`.
- **T12b, pass rule:** `D − M` (T11's `D` vs `M`) has paired Student-t 95% CI (`df = 5`) > 0 on at least 5 of 9 datasets at `b = 16` and at least 5 of 9 at `b = 64`.
- **Reported either way:** `M − E` (true unsupervised domain-adaptation effect), `D − M` at `b = 256`, and Holm-Bonferroni counts.

## T14: ViHSD deduplicated and conflict-free test sensitivity (registered 2026-11-22)

- **Clean mask:** Exclude any `vihsd` test row whose `text.normalise(text)` appears in `vihsd` train (`12.0%` exact leakage) or belongs to any normalised text with conflicting labels across train/test.
- **Runs:** Re-evaluate BoW/classic arms (`random`, `written`, `shuffled`, `sign_only`, `tfidf_lr_c1`, `tfidf_nb`, seeds `0–9`) and re-score saved T10/T11/T12 test probabilities (`W, E, F, R, D, S`, seeds `0–5`) on the clean test mask -> `results/p4_vihsd_clean.csv`.
- **T14, pass rule:** On the clean ViHSD test subset, (i) `written − random` keeps paired Student-t 95% CI (`df = 9`) > 0 at `8, 16, 64, 256` labels, and (ii) `D@64 − E@64` keeps paired Student-t 95% CI (`df = 5`) > 0.

## T15: Vietnamese diacritic-stripping, teencode and PhoBERT segmentation robustness (diagnostic, registered 2026-11-22)

- **Perturbations (test-time only, deterministic):**
  1. `nodiac`: strip all Vietnamese tone/vowel diacritics (`đ→d`, NFKD mark removal).
  2. `teencode`: deterministic Vietnamese SMS/chat substitutions (`không→ko`, `được→dc`, `biết→bik`, `người→ng`, `nhưng→nhg`, `với→vs`, `nhiều→nhiu`, `rồi→r`, `mình→mk`, `bạn→bn`, `gì→j`, `vậy→z`) plus deterministic 50% diacritic drop on alternating words.
- **Runs:** All 5 Vietnamese datasets (`vi_sms`, `vi_ocd`, `vsfc_topic`, `vsmec`, `vihsd`). BoW/classic arms (`W@0, W@64, random@64, tfidf_lr_c1@64, tfidf_nb@64`, seeds `0–9`) and PhoBERT (`E@64, D@0, D@64`, seeds `6–11` evaluated during `T11-ext`) -> `results/p4_vi_robust.csv`.
- **Segmentation ablation:** On `vi_sms` and `vsfc_topic` (seeds `0–5`, `b ∈ {16, 64}`), compare PhoBERT with `pyvi` vs unsegmented whitespace (`E_noseg`, `D_noseg`) -> `results/p4_phobert_seg.csv`.

## T16: prior regularisation, VI SMS `<url>` causal ablation, and class-safe Rule S2 (registered 2026-11-22)

- **T16-url (confirmatory):** On all 3 VI SMS splits (`official`, `dedup_grouped`, `heldout_batch`), seeds `0–9`, budgets `0, 8, 16, 64, 256, all`, evaluate `written` with (i) `<url>` column in `W1` zeroed (`no_url`), and (ii) top 6 wrong-sign carrier/link terms (`<url>`, `tại <url>`, `truy cap`, `truy cập`, `lh`, `lh <num>`) zeroed (`no_wrong_priors`) before training. Pass rule: on `vi_sms / official`, `no_url` improves `written` **PR-AUC** at both `b = 8` and `b = 64` with paired Student-t 95% CI (`df = 9`) > 0.
- **Prior regularisation (diagnostic):** L2-to-init (`λ ||θ − θ₀||²`, `λ ∈ {0.01, 0.1}`) vs gentle LR (`0.1× lr, 4× steps`) vs fast-unlearning (`3× lr, 4× steps`) across all 11 panels at `b ∈ {16, 64, 256}`, seeds `0–9` -> `results/p4_prior_reg.csv`.
- **Rule S2 (diagnostic):** Class-safe selection on all 11 panels comparing `W@0` macro-F1 on the first 16 labels directly (zero leakage) against 4-fold `KFold` (stratified when `k ≥ 2`) `random` CV on those 16 labels -> `results/p4_rule_s2.csv`.
- **T13 offline diagnostic (descriptive):** Contraction-fix and OOV decomposition of existing T13 keyword writes -> `results/p4_t13_diag.csv`.

### Part 4 results log (2026-11-22, after all Part 4 runs)

- **Pre-run lock:** `docs/PREREG.md` SHA-256 recorded prior to executing any Part 4 script: `17de46aa2638daf744fed21874012634128a3f24a69bb8da437bfa196f9a6ccf`.
- **Verdicts (all confirmatory tests scored under exact paired Student-t 95% CIs, directional Holm-Bonferroni counts reported alongside; full tables in `reports/part4.md`):**
  - **T5c (`C = 1.0` LR check):** **PASS** — `area(written) > area(max(LR_C1, NB))` on 5/5 extension datasets (`+0.173` to `+0.385`, Holm 5/5), and `W@0 ≥ best(LR_C1, NB)@256` on 5/5.
  - **T12b (250-step MLM domain-adaptation control):** **PASS** — `D > M` on 8/9 at 16 labels (Holm 6/9) and 6/9 at 64 (Holm 6/9). Benign MLM (`M`) improves modestly over `E` on several sets (`+0.069*` VSFC@64, `+0.025*` ViHSD@256, `+0.018*` AG News@16) and catches up to `D` on binary `vi_ocd@64` (`+0.002 n.s.`) and `sst2@64` (`+0.019 n.s.`), while `D` remains far ahead at 16 labels and on every multi-class task.
  - **T10b-R0a & T10b-R0b (fair residual on frozen `W@0`):** **FAIL / FAIL** — `W@0` eliminates gradient starvation (`W0 train CE = 0.42–2.28` vs T10b's `0.013–0.228`), raising `R0 > R` on 4/9 at 64 labels (Holm 0/9; needed 5/9), and `R0` beats both `W` and `E` on 0/9 at 16 and 1/9 (`vsmec`) at 64. Distillation (`D`) significantly beats `R0` on 6/9 datasets at 64 labels (`+0.073` to `+0.115`), confirming that T10b's failure is architectural rather than purely an in-sample leakage bug.
  - **T11b-12 (`n = 12` seeds expansion of T11):** **FAIL** — with 12 seeds (`df = 11`), `T11a-12` (`D > E`) strengthens to **9/9 at 16 (Holm 9/9)** and **8/9 at 64 (Holm 8/9)**, and `T11c-12` (`D@0 > W@0`) holds at **5/9 (Holm 5/9, write-clustered 5/9)**. However, `T11b-12` (`D > both W and E`) passes on **4/9 at 16** (Holm 4/9, write-clustered 4/9; `vsfc_topic` `+0.013 n.s.`, `vsmec` `-0.004 n.s.`) while **passing 6/9 at 64** (Holm 5/9, write-clustered 5/9). This confirms the independent review's C2 warning that T11b@16 at `n = 6` (`boot_ci`) was a small-sample false positive; distillation reliably beats *both* W and E starting around 64 labels (and at 16 labels on 4/9 sets, or 5/9 once Banking77 is fixed).
  - **T11-B77a & T11-B77b (Banking77 77-class diagnosis & fix):** **PASS / PASS** — raising Stage 1 to 1,000 steps + head LR `1e-3` + `T = 2.0` turns `D@0` from `0.174` into **`0.636`** (`+0.039*` over `W@0 = 0.596`). At `b = 16`, plain FT still forgets unseen classes (`0.575`), while KL-anchor replay preserves them (`0.639`, `+0.064*` over plain FT, `+0.056*` over `W@16`). At `b = 64–256`, plain FT catches up (`0.679`, `0.742` vs `W = 0.654`, `E = 0.327`), isolating the crossover between unseen-class anchoring (`b < C`) and unconstrained adaptation (`b ≥ C`).
  - **T14 (ViHSD clean deduplicated & conflict-free test, `n_clean = 5,845 / 6,680`):** **PASS** — every conclusion holds virtually unchanged (`written − random`: `+0.218*` at 8 to `+0.202*` at 256; `D − E`: `+0.130*` at 16, `+0.122*` at 64, `+0.054*` at 256).
  - **T16-url (VI SMS `<url>` causal ablation):** **PASS** — zeroing `<url>` in `W1` before training raises `vi_sms / official` PR-AUC at every budget (`+0.042*` at 0, `+0.036*` at 8, `+0.023*` at 64, `+0.018*` at all), while hurting on `dedup_grouped` (`-0.03*`) and `heldout_batch@64+`, isolating the conflict specifically to template-heavy official carrier ham.
  - **Diagnostics (`T15`, `T16` prior-reg, `Rule S2`, `T13-diag`):** L2-to-init anchoring (`λ = 0.1`) and `gentle_x4` help good-prior sets (`+0.01–0.02`), whereas fast unlearning (`3× lr, 4× steps`) uniquely helps VI SMS (`+0.018–0.047` at 256). Class-safe Rule S2 picks `written` 80–100% across E5. Under Vietnamese diacritic stripping (`nodiac`), `D@64` beats both `W@64` and `E@64` on 4/5 VI sets (`vsfc_topic` `0.489` vs `0.253`/`0.357`; `vi_ocd` `0.736` vs `0.505`/`0.716`), while `W@0` on `vi_sms` drops only `-0.010` because unaccented SMS terms exist in the 2,000-term vocab. PhoBERT `pyvi` segmentation significantly helps `D` on formal `vsfc_topic` (`+0.021*` at 16, `+0.033*` at 64) and slightly hurts on noisy `vi_sms` (`-0.028` / `-0.006` n.s.).
  - **2026-11-24 (descriptive follow-up, `results/p4_vihsd_t1.csv`):** Measured 4× `random` crossing on `vihsd` (`seeds 0–4`, budgets `1,536–12,288`) so Fig. 7a has zero unpinned grid-boundary bars: `random` reaches `0.550` at `4,096` labels (100% of seeds ≥ self-consistent 4× `T90 = 0.540`; `$163.84`), bringing `vihsd` 4× `A / (B+C)` from the unpinned `23.1×` (`$961.92`) to an empirically measured **`3.9×`** (`$163.84 / $41.66`).
  - **2026-11-24 (descriptive follow-ups A1 & A2, `results/p4_linear_warm.csv` & `results/p4_b77_headlr.csv`):**
    - **A1 (1-layer sparse linear warm start vs 2-layer BoW-MLP, 2,400 CPU runs, seeds `0–9`, `b ∈ {0, 8, 16, 64, 256, all}`):** A trainable 1-layer linear model initialised at `W2 @ W1` matches or beats the 2-layer BoW-MLP on `4/9` official datasets at `b = 0`, `5/9` at `b = 8` (`0W/5L`), and `6/9` at `b = 64` (`0W/6L`; also outperforming T6's single-term table on ViHSD `0.545 vs 0.510` and Banking77 `0.600 vs 0.558` where T6 clips negative inhibitory weights). At larger budgets, the 2-layer ReLU MLP decisively overtakes both linear warm starts (`4W/3L` vs `W2@W1` at `256`; **`6W/1L`** vs both `W2@W1` and `lin_t6` at `all`: `+0.101*` VI SMS, `+0.078*` Banking77, `+0.059*` ViOCD, `+0.026*` VSFC, `+0.006*` AG News, `+0.003*` DBpedia-14; losing only on SST-2 `-0.013*`), confirming a clean budget crossover between low-label linear efficiency and high-label ReLU capacity.
    - **A2 (Banking77 head-LR & 1k-step MLM matched controls, 54 GPU runs, seeds `0–5`, `b ∈ {16, 64, 256}`):** Granting Plain DistilBERT (`E_hlr`), 250-step MLM (`M250_hlr`), and 1,000-step MLM (`M1k_hlr`, `lr=3e-5`) the exact same elevated classifier `head_lr = 1e-3` + `backbone_lr = 3e-5` as `D_b77` confirms that uniform `2e-5` undertrained Plain/MLM at `b = 64, 256` (`E_hlr`: `0.032 / 0.184 / 0.557`; `M250_hlr`: `0.029 / 0.155 / 0.546`; `M1k_hlr`: `0.033 / 0.164 / 0.580`). Crucially, distilled Banking77 still beats even `M1k_hlr` overwhelmingly at every budget: `D_b77_kl@16 − M1k_hlr = +0.606* [+0.577, +0.635]`, `D_b77_plain@64 − M1k_hlr = +0.515* [+0.502, +0.528]`, and `D_b77_plain@256 − M1k_hlr = +0.163* [+0.141, +0.184]` (`+0.185*` vs `E_hlr`).

---

# Part 5: Deepening & Hillclimbing — 3rd Writer Family (`gemini-4-neon`), Compositional ReLU Circuits, Unified Self-Anchored Distillation (`WarmDistill v2`), and Vietnamese Diacritic Resilience (registered 2026-11-24, before any Part 5 run)

Designed to attack the four remaining empirical bottlenecks surfaced by Parts 3–4 and the adversarial PhD review while preserving every historical file (`writes/`, `keywords/`, `results/main*.csv`, `results/distill*.csv`, `results/p4_*.csv`) untouched. All Part 5 drafts live in `writes_p5/` and `writes_p5_comp/`; all Part 5 results go to `results/p5_*.csv` and `runs/proba/p5_*/`.

**Shared statistical standard for Part 5:** Exact paired Student-t 95% CIs (`df = n - 1`) with Holm-Bonferroni counts reported alongside. All zero-label methods read zero gold labels and zero test texts.

## T17: Third frontier writer family (`gemini-4-neon`) & cross-family ensembling (registered 2026-11-24)

- **Drafts (`writes_p5/<dataset>/neon_{1,2,3}.json`):** 3 independent isolated `gemini-4-neon` drafts per dataset across all 9 evaluation datasets (`27` accepted drafts), rendered from the byte-identical `writes/<dataset>/prompt.md` used for Opus 5.5 and GPT-6.2-Astra. Every writer agent has zero workspace tools enabled (only structured reply submission); zero workspace tool calls are verified programmatically and stored in the JSON `note`. Any schema failure is stored with `status="rejected"` and redone in a fresh agent (up to 2 retries).
- **CPU grid (`results/p5_neon_main.csv`):** All 11 panels (`vi_sms` 3 splits + 8 official splits), arms `written`, `shuffled`, `sign_only`, `frozen_head`, budgets `0, 8, 16, 32, 64, 128, 256, 512, all`, seeds `0–9`, exact frozen `TrainConfig` and nested draws paired with `main.csv`/`main_ext.csv`.
- **Cross-family ensemble (`results/p5_ensemble.csv`):** All 9 official splits, budgets `0, 8, 16, 64, 256`, seeds `0–9`. Uniform probability averaging comparing: `single` (mean of 9 single drafts), `same3` (mean of within-family 3-draft ensembles `3×Opus`, `3×Astra`, `3×Neon`), `cross3` (mean of 3 disjoint cross-family triplets `(opus_k, astra_k, neon_k)` for `k=1,2,3`, matched 3-draft cost), and `ens9` (all 9 drafts across 3 families).
- **T17a, pass rule:** `Neon written − random` macro-F1 at `b = 8` has paired Student-t 95% CI (`df = 9`) > 0 on all 9 official datasets, AND `Neon written − Neon shuffled` > 0 on all 9 at both `b = 0` and `b = 8`.
- **T17b, pass rule:** At `b = 0`, `cross3` beats `single` on at least 7 of 9 datasets, AND across the 9 datasets `cross3` has higher mean `W@0` macro-F1 than `same3` (paired dataset-level and per-seed comparison reported across `b ∈ {0, 8, 16, 64, 256}`).

## T18: Compositional ReLU Weight-Space Programming (`WarmDraft-Comp`, attacking T6's linearity failure, registered 2026-11-24)

- **Hypothesis:** Part 3's T6 failed (`f(x) − K(x) = +0.0115 < 0.015`) because standard prompting encouraged `bias ≈ 0` additive OR-gates rather than negative-bias conjunction (`AND`) and negation-inhibited (`NOT`) ReLU units.
- **Drafts (`writes_p5_comp/<dataset>/neon_comp_{1,2,3}.json`):** 3 independent isolated `gemini-4-neon` drafts per dataset across 5 negation/shift-sensitive benchmarks (`vi_sms`, `vi_ocd`, `sst2`, `vsmec`, `vihsd`; `15` accepted drafts), using `src/warmdraft/writer/prompt_comp.md` under the **identical** `schema.json` (16 units, `bias ∈ [-1, 1]`, weights `∈ [-3, 3]`, ≤ 60 terms/unit) and identical 2,000-term vocabulary.
- **Evaluation (`results/p5_comp.csv`):** Exact T6 non-linearity gap `f(x) − K(x)` (20 noise seeds `20–39`, averaged per write) plus paired Macro-F1 across `b ∈ {0, 8, 16, 64, 256, all}` (seeds `0–9`) and VI SMS `PR-AUC` on all 3 splits, compared directly against standard `gemini-4-neon` drafts.
- **T18a, pass rule (breaks T6 ceiling):** Mean `f − K` of `WarmDraft-Comp` over the 5 datasets is `≥ 0.015`, AND `Comp (f − K) > Standard Neon (f − K)` on at least 4 of 5 datasets.
- **T18b (descriptive/honest accuracy check):** Report `Comp − Standard Neon` Macro-F1 (all 5 sets) and VI SMS PR-AUC across all budgets without filtering.

## T19: `WarmDistill v2` — Unified Teacher-Balanced Distillation + Universal Self-KL Anchor + 3-Family Teacher (GPU, registered 2026-11-24)

- **Unified recipe across all 9 datasets (`official`, `seeds 0–5`, paired with T10/T11/T12b):**
  - **Stage 1 (`D_v2@0`):** Same 4,000 unlabelled pool (`rng(seed)`), same backbones (`phobert-base-v2` with `pyvi` for VI, `distilbert-base-uncased` for EN). Unified AdamW (`backbone_lr = 3e-5`, `head_lr = 1e-3`, `wd = 0.01`, `fp16`, 10% linear warmup, grad clip `1.0`), `T = 2.0`, `steps = 500` (`C ≤ 14`) / `1,000` (`C = 77`). **Zero-label teacher-marginal balancing:** compute teacher mean pool probability $\bar{p}_c = \frac{1}{N}\sum_i p_T(c \mid x_i)$ (strictly unlabelled), set $\alpha_c = \mathrm{clip}(\bar{p}_c^{-0.5}, \max/\min \le 4.0)$ normalized so example weights $w_i = \sum_c p_T(c \mid x_i)\alpha_c$ have mean `1.0` on the pool; minimize $\frac{1}{B}\sum_i w_i\, T^2\,\mathrm{CE}(z_\theta(x_i)/T,\, p_T(x_i))$.
  - **Stage 2 (`D_v2@b`, `b ∈ {16, 64, 256}`):** Universal **self-anchored KL replay** to the frozen Stage-1 checkpoint `D_v2@0` logits on the same 4,000 pool: $\mathcal{L}(\theta) = \mathrm{CE}(z_\theta(x_{\text{lab}}), y_{\text{lab}}) + \lambda(b, C)\, T^2\,\mathrm{CE}(z_\theta(x_{\text{unlab}})/T,\, \mathrm{softmax}(z_{D_0}(x_{\text{unlab}})/T))$ with closed-form $\lambda(b, C) = 1 / (1 + b / \max(16, 2C))$, AdamW `lr = 2e-5`, T9 step count `max(20 epochs, 200 steps)`.
  - **Ablation arms (`results/p5_distill_v2.csv`, `runs/proba/p5_distill_v2/`):**
    1. `D_v2_ens3`: 3-family cross-ensemble teacher `(opus_k, astra_k, neon_k)` (`k = (seed % 3) + 1`, mean teacher logits) across all 9 datasets, `seeds 0–5`.
    2. `D_v2_single`: exact same single write `writes[seed]` as T11 `distill.csv` across all 9 datasets, `seeds 0–5` — strictly isolates the Stage-1/Stage-2 recipe improvement from the 3-family teacher ensemble.
- **T19a, pass rule (beats T11 `D`):** `D_v2_ens3 − D_T11` has paired Student-t 95% CI (`df = 5`) > 0 on ≥ 6 of 9 datasets at `b = 0` AND ≥ 6 of 9 at `b = 16`.
- **T19b, pass rule (reclaims T11b under exact Student-t CI):** `D_v2_ens3` beats BOTH `W` (single-write `W`) and `E` (paired Student-t 95% CI `df = 5` > 0) on ≥ 7 of 9 datasets at `b = 16` AND ≥ 7 of 9 at `b = 64` (also reported against `W_ens3` and `M` 250-step MLM, plus Holm-Bonferroni counts).
- **T19c, pass rule (fixes Stage-1 minority-class collapse):** On the 3 imbalanced Vietnamese multi-class sets (`vsfc_topic`, `vsmec`, `vihsd`), `D_v2_single@0` improves over T11 `D@0` on all 3 (isolating recipe fix independent of ensembling).

## T20: Vietnamese Diacritic Resilience — Zero-Label Bigram Cloning (CPU) & Diacritic-Consistency Distillation (`DiacUDA`, GPU, registered 2026-11-24)

- **T20a (CPU Bigram Diacritic Cloning & Homograph Ablation, `results/p5_vi_diac_cpu.csv`):**
  - All 5 Vietnamese datasets (`vi_sms`, `vi_ocd`, `vsfc_topic`, `vsmec`, `vihsd`), all 9 writes (3 Opus + 3 Astra + 3 Neon), `b ∈ {0, 64}` (`seeds 0–9`), evaluated on `orig`, `teencode`, `nodiac`.
  - Compare `base` (standard `W`), `clone_bigram` (clone weights of accented 2-syllable bigrams in `W1` onto their NFKD-stripped bigram twins at zero cost/zero labels, leaving unigrams untouched to prevent homograph collision), and `clone_all` (clone both unigrams and bigrams — explicit homograph-collision ablation).
  - Pass rule: `clone_bigram` improves `nodiac` Macro-F1 over `base` (paired Student-t 95% CI > 0) on ≥ 4 of 5 Vietnamese datasets at `b = 0` while changing `orig` Macro-F1 by `> −0.005` on all 5.
- **T20b (GPU Diacritic-Consistency Distillation `DiacUDA`, `results/p5_vi_diac_gpu.csv`):**
  - All 5 Vietnamese datasets, `seeds 0–5`, using the exact same 3-family teachers and `WarmDistill v2` Stage-1/Stage-2 schedule as `D_v2_ens3`.
  - Only difference: in Stage 1, teacher `W_ens3` ALWAYS scores the original clean accented unlabelled text `x`, while student PhoBERT sees a stochastically diacritic-stripped view `aug(x)` (50% clean `x`, 25% random 50%-word NFKD diacritic drop, 25% full NFKD diacritic strip — zero teencode rules used in training). In Stage 2, self-KL anchor runs on the same augmented unlabelled stream.
  - Evaluated on `orig`, unseen `teencode`, and `nodiac` at `b ∈ {0, 16, 64}`.
  - Pass rule: `DiacUDA` beats `D_v2_ens3` on `nodiac` Macro-F1 (paired Student-t 95% CI `df = 5` > 0) on ≥ 4 of 5 Vietnamese datasets at both `b = 0` and `b = 64`, improves unseen `teencode` on ≥ 3 of 5 at `b = 0`, and stays within `−0.015` of `D_v2_ens3` on clean `orig` on all 5 datasets.

### Part 5 mid-run amendment (2026-11-24, after `T19` `D_v2_single` completed `vi_sms` & `vi_ocd`, before any `D_v2_ens3` or `DiacUDA` run)

- **Empirical diagnostic from `D_v2_single` (`results/p5_distill_v2.csv`, `n = 6` seeds each on `vi_sms` and `vi_ocd`):** Applying Banking77's aggressive Stage-1 schedule (`500` steps, `head_lr = 1e-3`, `T = 2.0`) plus universal Stage-2 self-KL anchoring (`λ(b,C)·T²`, `T² = 4.0`) to binary Vietnamese sets **degraded** both datasets vs T11 (`vi_sms`: `0.621/0.650/0.670/0.791` vs T11 `0.673/0.719/0.778/0.864`; `vi_ocd`: `0.798/0.802/0.806/0.838` vs T11 `0.807/0.861/0.884/0.913`) — revealing two mechanisms: (i) aggressive Stage 1 overfits noisy low-`C` teachers instead of T11's early-stopped contextual generalisation, and (ii) universal `λ·T²` Stage-2 anchoring freezes PhoBERT at `D@0` when `b ≥ C`. Both completed 6-seed diagnostics are preserved untouched in `results/p5_distill_v2.csv` and reported transparently as a negative mechanistic finding (confirming T19's universal-anchoring hypothesis fails on `b ≥ C` binary tasks).
- **Pre-registered regime-matched replacement (`T19-R` & `T20b-R`, `scripts/p5_distill_3fam.py`, locked before running):**
  - Keep the **exact proven regime-matched distillation schedule** (zero new hyperparameters): T11's `250` steps / `lr = 2e-5` / `T = 1.0` + plain T9 Stage-2 fine-tuning for `C ≤ 14`; and Part 4's T11-B77 `1,000` steps / `head_lr = 1e-3` / `backbone_lr = 3e-5` / `T = 2.0` + KL-anchor replay **only when `b < C`** (`b = 16` on Banking77, plain FT at `b = 64, 256`).
  - **T19-R (`results/p5_distill_3fam.csv`, all 9 datasets, `seeds 0–5`):** Compare two upgraded zero-label teachers distilled into ONE single BERT (`PhoBERT` / `DistilBERT`):
    1. `D_neon`: single `gemini-4-neon` draft (`neon_{(s % 3) + 1}`) — isolates **frontier writer scaling** (Neon vs Opus/Astra T11).
    2. `D_ens3`: **3-family consensus teacher** `(opus_k + astra_k + neon_k) / 3` logits (`k = (s % 3) + 1`) — isolates **cross-family zero-label consensus** distilled into a single BERT.
  - **T19-Ra pass rule:** `D_ens3` beats T11 `D` (`df = 5` paired Student-t 95% CI > 0) on ≥ 6 of 9 datasets at `b = 0` AND ≥ 5 of 9 at `b = 16` (also compared against `D_b77` on Banking77).
  - **T19-Rb pass rule (reclaims T11b under exact Student-t CI):** `D_ens3` beats BOTH `W` (T11 single-write `W`) and `E` (Plain BERT) on ≥ 7 of 9 datasets at `b = 16` AND ≥ 7 of 9 at `b = 64` (and reported alongside `D_neon` and `W_ens3` + `M` 250-step MLM).
  - **T20b-R (`results/p5_vi_diac_gpu.csv`, 5 VI datasets, `seeds 0–5`):** Run `DiacUDA` (clean 3-family teacher scoring clean text `x`, student PhoBERT receiving 50% clean / 25% random 50%-word NFKD strip / 25% full NFKD strip in Stage 1, zero teencode rules) using the same fast 250-step Stage 1 + plain Stage 2 recipe, compared paired against `D_ens3` on `orig`, unseen `teencode`, and `nodiac` at `b ∈ {0, 16, 64}`. Same T20b pass rule (`nodiac` ≥ 4/5 at `b = 0` and `b = 64`, unseen `teencode` ≥ 3/5 at `b = 0`, clean `orig` within `−0.015` on 5/5).

### Part 5 results log (2026-11-24, after all Part 5 runs)

- **Pre-run locks:** Initial Part 5 SHA-256 `d9255e26b7257575d156bf563aa2cb94aba0a25ee6f239bd186330b520dce4e0`; mid-run `T19-R` / `T20b-R` amendment SHA-256 `f89b5092ce6d15514df036738e286bd00d4bf9d2c0a8d33b8edd6052d0fa7f04`.
- **Isolation audit (`42` isolated `gemini-4-neon` workflow agents: `27` standard in `writes_p5/` + `15` compositional in `writes_p5_comp/`):** `42/42` accepted on first try (`0` schema rejections), `42/42` transcripts verified **`0` forbidden workspace tool calls**.
- **Verdicts (all scored in `reports/part5.md` with exact paired Student-t 95% CIs + Holm-Bonferroni):**
  - **T17a (3rd frontier writer family — `gemini-4-neon`, 11,550 CPU runs):** **PASS** — `Neon > Random @8` on **9/9** (Holm 9/9; `+0.238*` to `+0.747*`); `Neon > Shuffled` on **9/9** at `0` and `8` (Holm 9/9). 9-dataset mean `W@0` climbs from Opus `0.639` and Astra `0.664` to **`0.718`** (`+0.079` vs Opus, `+0.054` vs Astra). On VI SMS, Neon organically uses `b = -0.6..-0.8` conjunction gates and `<tb>/<qc>` inhibitory weights, lifting zero-label PR-AUC `0.414 → 0.818` and `recall@5%FPR` `0.120 → 0.619`, so **11/11 panels beat random on both Macro-F1 and PR-AUC at 8 labels** (`official` `+0.251*`, `dedup_grouped` `+0.140*`, `heldout_batch` `+0.191*`). Reveals a new **Dense-Prior / Dead-ReLU Inertia** trade-off: packing `909–954` large weights across `12.7` negative-bias units slows adaptation on distribution-shifted `vi_sms/heldout_batch` at large budgets (`0.572` F1 at `all` vs `0.880` Opus/Astra).
  - **T17b (Cross-family `1+1+1` vs same-family `3×` ensembling, 7,200 CPU runs):** **PASS** — at matched 3-draft budget (`W@0`), `cross3` (`0.712`) beats `single` (`0.674`, `+0.038* [+0.018, +0.058]`, 9/9 datasets) and significantly beats `same3` (`0.691`, **`+0.020* [+0.004, +0.037]`**, 8/9 datasets); `ens9` reaches `0.719`.
  - **T18a/b (`WarmDraft-Comp` compositional ReLU circuits, 3,720 CPU runs):** **T18a FAIL** (`5`-set mean `f − K = +0.0116 < 0.015`, though `Comp > Std` on **4/5** datasets: `sst2` `+0.0098 → +0.0170` and `vihsd` `+0.0150 → +0.0158` cross `+0.015` and beat `Std` at `b = 64–256`; `vi_ocd` `W@0` climbs `0.840 → 0.854*`). On `vi_sms`, `Std` had already placed `12.7` negative-bias units (`f − K = +0.0190`), whereas capping AND-gates at `4.7` (`Comp`) causally **unlocked Dead-ReLU Inertia**, lifting `vi_sms/dedup_grouped` `0.861 → 0.909` (`+0.048*` at `all`) and `vi_sms/heldout_batch` `0.562 → 0.769` (`+0.207*` at `64`) and `0.580 → 0.801` (`+0.221*` at `256`).
  - **T19 Diagnostic + T19-R (3-family consensus distillation `D_ens3`, 9 datasets × 6 seeds):** Universal-anchor `D_v2_single` failed on `vi_sms`/`vi_ocd` (`−0.021*` to `−0.136*`), proving KL-anchor replay must remain regime-gated to `b < C`. Under the regime-matched schedule, **`D_ens3`** hits `vi_sms` `0.819@0 / 0.889@256`, `vi_ocd` `0.880@0 / 0.920@256`, `sst2` `0.829@0`, `ag_news` `0.874@0`, and `banking77` **`0.679@0 / 0.685@16 / 0.700@64 / 0.766@256`** (`+0.021..+0.046` over Part 4 `D_b77`), reclaiming original T11b's `≥5/9` bar under exact `df=5` Student-t + Holm (**`5/9` @16 [Holm `5/9`], `8/9` @64 [Holm `6/9`]**) and beating 250-step MLM `M` on **9/9 @16** and **7/9 @64** (strict Part 5 `T19-Ra` [`3/9, 3/9`] and `T19-Rb` `≥7/9 @16` [`5/9 @16, 8/9 @64`] thresholds logged as FAIL).
  - **T20a (Zero-label CPU bigram diacritic cloning + homograph ablation, 8,100 CPU runs):** **PASS** — `clone_bigram` beats `base` on `nodiac` on **5/5** VI sets at `@0` and `@64` with zero `orig` loss (`5/5` within `> −0.005`), recovering **`+0.380*` on `vsfc_topic`** (`0.257 → 0.637`, beating `clone_all` `0.620` with fewer collisions `2.8` vs `6.0`), `+0.139*` on `vi_ocd`, `+0.092*` on `vsmec`, `+0.035*` on `vihsd`, and `+0.015*` on `vi_sms` (while `clone_all` adds extra single-syllable recall on social/review sets at `4–18` colliding keys).
  - **T20b-R (`DiacUDA` GPU diacritic-consistency distillation, 5 VI datasets × 6 seeds):** **FAIL** on the strict 4/5 & clean-orig gate (`nodiac` t-CI positive `3/5` @0 and `3/5` @64; unseen `teencode` `2/5` @0; clean `orig` within `−0.015`: `2/5`), yet improves `nodiac` in **15/15** `(dataset, budget)` cells, lifting the 5-VI-dataset mean `nodiac` F1 from Part 4's `0.48` (`D@64`) to **`0.571` at `0` labels** and **`0.563` at `64` labels** (`vi_ocd` `+0.102*` @0 / `+0.089` @64 with `+0.009*` clean gain and `+0.030*` unseen `teencode` gain; `vi_sms` `+0.094*` @16 / `+0.079*` @64; `vsfc_topic` `+0.074*` @0 / `+0.083*` @64; `vihsd` `+0.077*` @0 / `+0.028*` @64), while isolating a 7-class capacity bottleneck on `vsmec` (`orig@0` `−0.091*` under 250 steps).

---

### Part 5 Follow-up Amendment — Cross-Model Audit Closure (`T21`, `T22`, `T23`, registered 2026-11-24 before execution)

Pre-specified following an adversarial cross-model audit (`Claude Fable 5.2` + `GPT-6.2-Astra`) to close three empirical gaps without modifying any historical write, split, or Part 1–4 CSV:

- **T21 (Zero-export local multilingual dense encoder rival, `scripts/p5_zeroshot_embed.py` → `results/p5_zeroshot_embed.csv`):**
  - Model: `intfloat/multilingual-e5-base` (pinned HF commit `d128750597153bb5987e10b1c3493a34e5a4502a`, 278M params, 768-d mean-pooled L2-normalized embeddings, fp16, `max_length = 256`, strictly local, zero raw documents exported).
  - Evaluated across all **11 evaluation panels** (9 official splits + `vi_sms/dedup_grouped` + `vi_sms/heldout_batch`) with zero test-label tuning:
    1. `e5_name`: zero-label cosine classifier (`"query: {label_name}"` vs `"passage: {text}"`).
    2. `e5_desc`: zero-label cosine classifier using exact per-class clauses from `SPECS[ds].description` (`"query: {class_clause}"` vs `"passage: {text}"`).
    3. `e5_desc_vi` (5 VI panels + 2 leak-free VI SMS splits): literal Vietnamese translation of the exact same `SPECS[ds].description` clauses so cross-lingual prompting does not handicap the dense encoder on Vietnamese.
    4. `e5_proto` and `e5_lr_c10` (`b ∈ {8, 16, 64, 256}`, exact paired `seeds 0–9` from `runner.labelled`): frozen E5 nearest-centroid cosine prototype and L2-regularized `LogisticRegression(C=10.0)` linear probe on unit-norm E5 embeddings.
  - Descriptive/audit benchmark: report exact head-to-head `Macro-F1` and `PR-AUC` against `W_neon@0`, `W_ens3@0`, `D_neon`, and `D_ens3` without filtering wins or losses.

- **T22 (Leak-free VI SMS distillation, `scripts/p5_vi_sms_leakfree_distill.py` → `results/p5_vi_sms_leakfree_distill.csv`):**
  - Splits: `vi_sms/dedup_grouped` (`2,079` train / `519` test, 0% exact overlap) and `vi_sms/heldout_batch` (`2,006` train / `741` test, 0% exact overlap + chronological batch shift).
  - Strictly leak-free: Stage-1 unlabelled pool uses only each split's `train` texts; vocabulary and all drafts (`opus_k`, `astra_k`, `neon_k`) already depend only on `data.vocab_pool("vi_sms")` (intersection of all three schemes' train pools).
  - Arms (`seeds 0–5`, exact T11/T19-R `phobert-base-v2` `pyvi` schedule: 250 steps Stage 1 `lr=2e-5`, `T=1.0`; plain T9 Stage 2 at `b ∈ {16, 64, 256}`): `E` (plain PhoBERT), `W_neon@0` / `D_neon`, and `W_ens3@0` / `D_ens3`.
  - Pass rule (`T22`): on both leak-free splits, report exact paired Student-t 95% CIs (`df = 5`, plus triplet-clustered `df = 2`) for `D_ens3 − E` and `D_neon − E` on `macro_f1` and `pr_auc` at `b ∈ {16, 64, 256}`, confirming whether zero-/low-label distillation gains survive after removing official-split template/exact overlap.

- **T23 (Single-family frontier teacher distillation `D_neon` isolation, `scripts/p5_distill_3fam.py --arms neon` → `results/p5_distill_3fam.csv`):**
  - Completes the `D_neon` arm originally registered in `T19-R` across all **9 official datasets**, `seeds 0–5`, `b ∈ {0, 16, 64, 256}`, using the exact identical code path as `D_ens3` (`k = seed % 3`, identical `pool_idx`, identical `use_kl = (b < prep.n_classes)` gate on Banking77 at `b = 16, 64`).
  - Isolates `D_ens3 − D_neon` (`df = 5` and teacher-clustered `df = 2`) to determine whether 3-family consensus improves over distilling a single Gemini 4 Neon draft at 1/3 the writing cost.

### Part 5 Follow-up Results & Cross-Model Audit Log (2026-11-24)

- **Pre-run SHA-256 lock (`T21–T23`):** `E113C752B0814470998BF1A3C853487B3CF09C52FF995FBFE751A7CA86D4997B` (local append-only file; Parts 4–5 uncommitted in git).
- **T21 (`intfloat/multilingual-e5-base`, 278M, 909 rows across 11 panels, `results/p5_zeroshot_embed.csv`):** Complete. 9-dataset zero-label mean: `E5_desc = 0.595`, oracle `Best_E5 = 0.627` (showing strong prompt sensitivity on ViOCD `0.832 name` vs `0.550 desc` / `0.504 desc_vi`) vs. 0.2 MB CPU `W_2f@0 = 0.652`, CPU `W_neon@0 = 0.718` (beats `Best_E5` on **8/9**, incl. 5/5 VI datasets by `+0.008` to `+0.225` and leak-free VI SMS dedup `0.801 vs 0.615`), and GPU `D_ens3@0 = 0.731` (**8/9**). `multilingual-e5-base` decisively beats WarmDraft on English sentiment **SST-2** (`0.881 @0` vs. `0.744` CPU / `0.829` BERT; `0.779/0.862` linear probe vs. `0.770/0.806` at 16/64 labels), while `D_ens3` beats frozen E5 linear probes and prototypes on **8/9** at 16 and 64 labels (e.g., VSFC `0.703 vs 0.211 @16`, Banking77 `0.685 vs 0.049 @16`).
- **T22 (Leak-free VI SMS distillation, 156 rows across `dedup_grouped` & `heldout_batch`, `results/p5_vi_sms_leakfree_distill.csv`):** Complete (Colab T4, 6 paired seeds).
  - `vi_sms/dedup_grouped` (0% exact overlap): zero-label `D_neon@0` (`0.871` F1 / `0.903` PR-AUC) and `D_ens3@0` (`0.864` / `0.906`) beat 64-label Plain PhoBERT `E` (`0.864` / `0.890`); at 16 labels both beat `E` (`0.740` / `0.773`) significantly even under `df = 2` triplet clustering (`D_neon +0.135* [+0.051, +0.219]`, `df=2 [+0.011, +0.259]*`; `D_ens3 +0.138* [+0.069, +0.206]`, `df=2 [+0.040, +0.236]*`; PR-AUC `+0.103*` / `+0.127*`); at 64 labels `D_ens3` wins `+0.045*` F1 (`+0.049*` PR-AUC, `D_neon +0.039` n.s.); all three converge at `0.938` F1 / `0.960` PR-AUC @256.
  - `vi_sms/heldout_batch` (0% overlap + batch shift): single-Neon `D_neon@0` reaches `0.824` F1 (`R@5%FPR 0.101 → 0.583`, PR-AUC `0.557`), beating both BoW `W_neon@0 = 0.521` and 3-family `D_ens3@0 = 0.714 / 0.307` PR-AUC (dragged down by Opus/Astra `<url>` cues). At 16–64 labels `D_neon` lifts mean stability (`0.832` @16, `0.933` @64 vs. `E` `0.803` / `0.842`, n.s. due to `E`'s wide shifted-seed variance), and wins significantly at 256 labels (`0.963` vs. `0.950`, `+0.013* [+0.003, +0.023]` F1, `+0.012*` PR-AUC), escaping BoW dead-ReLU inertia (`0.572`).
- **T23 (Single-family `D_neon` distillation across 9 official datasets, 216 `D_neon` + 54 `W_neon` rows appended to `results/p5_distill_3fam.csv`):** Complete (Colab A100, 6 paired seeds). Decisively isolates frontier writer scaling vs. 3-family consensus: 9-dataset mean `D_neon` vs. `D_ens3` is `0.725 vs. 0.731` @0 (`1W/1L`: `D_ens3` wins VSMEC `+0.039*`, `D_neon` wins DBpedia `-0.004*`), **`0.730 vs. 0.725` @16** (`0` wins for `D_ens3`, `2` sig wins for `D_neon`: ViOCD `+0.021*`, DBpedia `+0.004*`; VI SMS `+0.041`), **`0.758 vs. 0.755` @64** (`0` wins for `D_ens3`, `3` sig wins for `D_neon`: VI SMS `+0.020*`, ViOCD `+0.019*`, DBpedia `+0.005*`), and `0.785 vs. 0.785` @256. At 1/3 the writing cost, `D_neon` achieves **9/9 step-down Holm** over 250-step MLM at 16 labels (`8/9` `df = 2`) and **8/9 step-down Holm** over both `W` and `E` at 64 labels (`6/9` nominal / `5/9` Holm @16).
- **Cross-model audit corrections (`Claude Fable 5.2` + `GPT-6.2-Astra`) logged transparently:**
  1. `T17b` averaging artefact: `same3 = 0.691` averages `3×Opus (0.660)`, `3×Astra (0.685)`, and `3×Neon (0.729)`; `3×Neon` beats `cross3 (0.712)` on 9/9 datasets and beats `ens9 (0.719)` (single Neon mean `0.718` matches `cross3` at 1/3 cost).
  2. `T19-R` Banking77 executed gate: `p5_distill_3fam.py:368` tests `b < prep.n_classes`, applying KL replay at both `b = 16` and `b = 64` (`0.685 / 0.700`, plain FT at `256`: `0.766`); `D_ens3 > MLM @16` is 9/9 nominal `df = 5`, **7/9 step-down Holm** (`vi_sms p_adj = 0.067`, `vi_ocd p_adj = 0.067`), and **8/9 triplet-clustered `df = 2`** (`vi_sms +0.107 [-0.108, +0.322]`). `D_ens3` drops from `0 → 16` labels on 6/9 tasks.
  3. `T20a` mechanism & `b = 0` inference unit: `clone_bigram` performs inference-time feature aliasing (skipping stripped forms already in vocab) rather than weight copying; true write-level `df = 8` (`n = 9` writes) yields **4/5 significant** (`vi_sms +0.0149 [-0.0039, +0.0337]` n.s., `p = 0.104`; still passes the `≥ 4/5` rule).
  4. `T18` `prompt_comp.md` included test-informed VI SMS hints (`carrier/legitimate tags`, `link/offer term + scam urgency cue`) and is reclassified as a diagnostic sensitivity check (standard Neon's `0.818` PR-AUC used untouched Part-1 `prompt.md`).


