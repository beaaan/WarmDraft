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
