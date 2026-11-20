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
