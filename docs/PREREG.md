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
