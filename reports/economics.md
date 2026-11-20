# Economics: which way of spending money reaches a usable classifier cheapest

Rules: `docs/PREREG.md`. Label price main value 1,000 VND (= $0.040); exchange rate 25,000 VND/USD (assumption). LLM costs are the real $ reported by the omp session, including agent-harness overhead (biased against the LLM strategies).

## LLM unit costs (mean of Opus 5.5 and GPT-6.2-Astra)

| dataset   |   one write ($) |   label 500-text pool ($) |   pool label accuracy, opus |   pool label accuracy, astra |
|:----------|----------------:|--------------------------:|----------------------------:|-----------------------------:|
| vi_sms    |           0.23  |                     0.728 |                       0.984 |                        0.988 |
| vi_ocd    |           0.158 |                     0.493 |                       0.944 |                        0.944 |
| sst2      |           0.221 |                     0.32  |                       0.95  |                        0.944 |
| ag_news   |           0.233 |                     0.632 |                       0.93  |                        0.92  |

## Cost to reach the target (main price)

Cell: total $ (human labels needed). First crossing on the dense grid, no interpolation.

| dataset / split        | target      | A                     | B                    | C                     | B+C                 | S                    |
|:-----------------------|:------------|:----------------------|:---------------------|:----------------------|:--------------------|:---------------------|
| vi_sms / official      | T90 = 0.824 | $8.00 (200 labels)    | $12.23 (300 labels)  | $0.73 (0 labels)      | $0.96 (0 labels)    | $12.23 (300 labels)  |
| vi_sms / official      | T80 = 0.733 | $3.60 (90 labels)     | $3.83 (90 labels)    | $0.73 (0 labels)      | $0.96 (0 labels)    | $3.83 (90 labels)    |
| vi_ocd / official      | T90 = 0.808 | $12.00 (300 labels)   | $5.56 (135 labels)   | $0.49 (0 labels)      | $0.65 (0 labels)    | $5.56 (135 labels)   |
| vi_ocd / official      | T80 = 0.718 | $1.60 (40 labels)     | $0.16 (0 labels)     | $0.49 (0 labels)      | $0.65 (0 labels)    | $0.88 (18 labels)    |
| ag_news / official     | T90 = 0.796 | $4800.00 (all labels) | $41.19 (1024 labels) | $4800.63 (all labels) | $8.87 (200 labels)  | $41.19 (1024 labels) |
| ag_news / official     | T80 = 0.707 | $18.00 (450 labels)   | $0.23 (0 labels)     | $0.63 (0 labels)      | $0.87 (0 labels)    | $0.95 (18 labels)    |
| sst2 / official        | T90 = 0.703 | $2693.96 (all labels) | $27.22 (675 labels)  | $2694.28 (all labels) | $27.54 (675 labels) | $41.18 (1024 labels) |
| sst2 / official        | T80 = 0.625 | $18.00 (450 labels)   | $0.22 (0 labels)     | $12.32 (300 labels)   | $0.54 (0 labels)    | $1.82 (40 labels)    |
| vi_sms / dedup_grouped | T90 = 0.847 | $8.00 (200 labels)    | $8.23 (200 labels)   | $0.73 (0 labels)      | $0.96 (0 labels)    | $8.23 (200 labels)   |
| vi_sms / dedup_grouped | T80 = 0.753 | $2.40 (60 labels)     | $0.55 (8 labels)     | $0.73 (0 labels)      | $0.96 (0 labels)    | $2.63 (60 labels)    |
| vi_sms / heldout_batch | T90 = 0.844 | $5.40 (135 labels)    | $80.47 (all labels)  | $0.73 (0 labels)      | $0.96 (0 labels)    | $8.23 (200 labels)   |
| vi_sms / heldout_batch | T80 = 0.751 | $3.60 (90 labels)     | $2.63 (60 labels)    | $0.73 (0 labels)      | $0.96 (0 labels)    | $1.83 (40 labels)    |

## Cheapest strategy to T90 at each label price

| dataset / split        | 500         | 1000        | 2000         | 3000         |
|:-----------------------|:------------|:------------|:-------------|:-------------|
| ag_news / official     | B+C ($4.87) | B+C ($8.87) | B+C ($16.87) | B+C ($24.87) |
| sst2 / official        | B ($13.72)  | B ($27.22)  | B ($54.22)   | B ($81.22)   |
| vi_ocd / official      | C ($0.49)   | C ($0.49)   | C ($0.49)    | C ($0.49)    |
| vi_sms / dedup_grouped | C ($0.73)   | C ($0.73)   | C ($0.73)    | C ($0.73)    |
| vi_sms / heldout_batch | C ($0.73)   | C ($0.73)   | C ($0.73)    | C ($0.73)    |
| vi_sms / official      | C ($0.73)   | C ($0.73)   | C ($0.73)    | C ($0.73)    |

## Value of one write, in human labels

Extra labels the random start needs to match the written start's mean F1 at that budget.

| dataset / split        |   at 8 |   at 18 |   at 40 |   at 90 | at 200   |
|:-----------------------|-------:|--------:|--------:|--------:|:---------|
| vi_sms / official      |     19 |      22 |      20 |       0 | 0        |
| vi_ocd / official      |    127 |     117 |     160 |     210 | 100      |
| ag_news / official     |    667 |     657 |     635 |     585 | 824      |
| sst2 / official        |    667 |     657 |     635 |     934 | ≥ 824    |
| vi_sms / dedup_grouped |     82 |      72 |      50 |      45 | 0        |
| vi_sms / heldout_batch |      4 |       0 |       0 |       0 | 0        |

## Break-even volume against direct LLM classification (D)

D pays per message forever; the BoW model costs ≈0 per message after it is built. Volume above which building B is cheaper than running D, when B gets within 0.02 macro-F1 of D.

| dataset / split        |   D macro-F1 (200 sample) |   best BoW macro-F1 (any strategy, any budget) |   D $ per 1,000 msgs | break-even volume vs B                       |   cheapest T90 build, in D messages |
|:-----------------------|--------------------------:|-----------------------------------------------:|---------------------:|:---------------------------------------------|------------------------------------:|
| vi_sms / official      |                     0.921 |                                          0.916 |                1.485 | B never gets within 0.02 of D (B best 0.884) |                                 490 |
| vi_ocd / official      |                     0.94  |                                          0.898 |                1.2   | B never gets within 0.02 of D (B best 0.891) |                                 410 |
| ag_news / official     |                     0.919 |                                          0.884 |                1.185 | B never gets within 0.02 of D (B best 0.879) |                               7,483 |
| sst2 / official        |                     0.937 |                                          0.781 |                0.892 | B never gets within 0.02 of D (B best 0.766) |                              30,524 |
| vi_sms / heldout_batch |                     0.986 |                                          0.938 |                1.443 | B never gets within 0.02 of D (B best 0.880) |                                 504 |

![cost curves](figures/cost_curves.png)

## Rule S: how often it picked the written start

|                             | rule S choice   |
|:----------------------------|:----------------|
| ('ag_news', 'official')     | 98% written     |
| ('sst2', 'official')        | 75% written     |
| ('vi_ocd', 'official')      | 90% written     |
| ('vi_sms', 'dedup_grouped') | 58% written     |
| ('vi_sms', 'heldout_batch') | 80% written     |
| ('vi_sms', 'official')      | 82% written     |
