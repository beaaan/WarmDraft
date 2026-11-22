# Economics: which way of spending money reaches a usable classifier cheapest

Rules: `docs/PREREG.md`. Label price main value 1,000 VND (= $0.040); exchange rate 25,000 VND/USD (assumption). LLM costs are the real $ reported by the omp session, including agent-harness overhead (biased against the LLM strategies).

## Headline: the full WarmDraft recipe against human labels only

B+C = the LLM writes the first layer **and** labels a 500-text pool; humans then add labels. A = human labels, random start. Cost to reach T90 (90% of A's all-label macro-F1). Ratio CI and P(B+C cheaper) come from 2,000 paired resamples of the 10 seeds; the target is held fixed. Picking B+C as the headline was post hoc on the original six panels (logged in PREREG); on the five new datasets it is the pre-registered prediction P4.

| dataset / split        | set                    |   A labels | A $       |   B+C labels | B+C $   | A/B+C                       |   P(B+C cheaper) |
|:-----------------------|:-----------------------|-----------:|:----------|-------------:|:--------|:----------------------------|-----------------:|
| vi_sms / official      | original (exploratory) |        200 | $8.00     |            0 | $0.96   | 8.4× [5.6, 8.4]             |            1     |
| vi_ocd / official      | original (exploratory) |        300 | $12.00    |            0 | $0.65   | 18.4× [12.3, 18.4]          |            1     |
| ag_news / official     | original (exploratory) |     120000 | $4,800.00 |          200 | $8.87   | 541.4× [541.4, 766.1]       |            1     |
| sst2 / official        | original (exploratory) |      67349 | $2,693.96 |          675 | $27.54  | 97.8× [97.8, 145.3]         |            1     |
| vi_sms / dedup_grouped | original (exploratory) |        200 | $8.00     |            0 | $0.96   | 8.4× [8.4, 12.5]            |            1     |
| vi_sms / heldout_batch | original (exploratory) |        135 | $5.40     |            0 | $0.96   | 5.6× [3.8, 5.6]             |            1     |
| vsfc_topic / official  | new (confirmatory, P4) |      11426 | $457.04   |            0 | $0.75   | 610.1× [610.1, 610.1]       |            1     |
| vsmec / official       | new (confirmatory, P4) |       5548 | $221.92   |            0 | $0.73   | 305.0× [305.0, 305.0]       |            1     |
| vihsd / official       | new (confirmatory, P4) |      24048 | $961.92   |        24048 | $962.62 | 1.0× [1.0, 23.1]            |            0.049 |
| banking77 / official   | new (confirmatory, P4) |      10003 | $400.12   |        10003 | $401.18 | 1.0× [1.0, 1.0]             |            0     |
| dbpedia14 / official   | new (confirmatory, P4) |     112000 | $4,480.00 |            0 | $1.14   | 3,937.8× [3,937.8, 3,937.8] |            1     |

**P4** (B+C cheaper than A to T90 on every new dataset at 1,000 VND): **not confirmed**. B+C is cheaper on 3 of 5 (vsfc_topic, vsmec, dbpedia14).

Lowest P(B+C cheaper) at T90 across all four label prices: new panels 0.0000, original panels 0.9995. T80 results (all prices) are in the full table below.

![headline](figures/headline_cost.png)

**Limits of the headline**, always reported with it:
- On the Vietnamese original panels most of the saving comes from the LLM-labelled pool (C). C alone is cheaper than B+C there, so the written weights add little or nothing; see the strategy tables.
- On the new datasets the saving comes from the written start (B), not the pool: under the frozen short schedule a random start trained on ≤1,024 labels (A) or on the 500-text pool (C) never reaches T90, so A is charged for the whole training set. Large ratios therefore compare a drafted classifier with an undertrained random one under this protocol; `reports/longtrain_ext.md` checks this with 4× training.
- "A needs all labels" only means A misses T90 at 1,024, the largest dense budget. Measured crossings (`reports/prospective.md`, T1): A reaches T90 at 2,048 labels on AG News and SST-2 (frozen schedule) and at 1,536 on VSFC and VSMEC (4× training). At those crossings A costs $81.92 or $61.44, so the ratios fall to about 9× (AG News), 3× (SST-2), 82× (VSFC) and 84× (VSMEC; B+C costs from the frozen schedule).
- Where the written start cannot reach T90 below all labels (ViHSD, Banking77), B+C costs A plus the LLM spend.
- With enough human labels A overtakes B+C on some panels (ceiling table), and D (the LLM classifying every message) is more accurate than any bag-of-words model.

| dataset / split        |   A best ≤1024 labels |   B+C best ≤1024 labels |   A all labels |
|:-----------------------|----------------------:|------------------------:|---------------:|
| vi_sms / official      |                 0.879 |                   0.871 |          0.916 |
| vi_ocd / official      |                 0.865 |                   0.842 |          0.898 |
| ag_news / official     |                 0.784 |                   0.806 |          0.884 |
| sst2 / official        |                 0.673 |                   0.719 |          0.781 |
| vi_sms / dedup_grouped |                 0.917 |                   0.913 |          0.941 |
| vi_sms / heldout_batch |                 0.917 |                   0.859 |          0.938 |
| vsfc_topic / official  |                 0.406 |                   0.68  |          0.723 |
| vsmec / official       |                 0.172 |                   0.407 |          0.397 |
| vihsd / official       |                 0.323 |                   0.545 |          0.608 |
| banking77 / official   |                 0.473 |                   0.68  |          0.882 |
| dbpedia14 / official   |                 0.811 |                   0.905 |          0.961 |

### B+C against A, every target and price

| dataset / split        | target   |   price |   A labels |   B+C labels |      A $ |   B+C $ |    A/B+C |       lo |       hi |   P(B+C cheaper) |
|:-----------------------|:---------|--------:|-----------:|-------------:|---------:|--------:|---------:|---------:|---------:|-----------------:|
| vi_sms / official      | T90      |     500 |        200 |            0 |     4    |    0.96 |     4.18 |     2.82 |     4.18 |           1      |
| vi_sms / official      | T90      |    1000 |        200 |            0 |     8    |    0.96 |     8.35 |     5.64 |     8.35 |           1      |
| vi_sms / official      | T90      |    2000 |        200 |            0 |    16    |    0.96 |    16.7  |    11.28 |    16.7  |           1      |
| vi_sms / official      | T90      |    3000 |        200 |            0 |    24    |    0.96 |    25.06 |    16.91 |    25.06 |           1      |
| vi_sms / official      | T80      |     500 |         90 |            0 |     1.8  |    0.96 |     1.88 |     0.84 |     1.88 |           0.9335 |
| vi_sms / official      | T80      |    1000 |         90 |            0 |     3.6  |    0.96 |     3.76 |     1.67 |     3.76 |           1      |
| vi_sms / official      | T80      |    2000 |         90 |            0 |     7.2  |    0.96 |     7.52 |     3.34 |     7.52 |           1      |
| vi_sms / official      | T80      |    3000 |         90 |            0 |    10.8  |    0.96 |    11.28 |     5.01 |    11.28 |           1      |
| vi_ocd / official      | T90      |     500 |        300 |            0 |     6    |    0.65 |     9.22 |     6.14 |     9.22 |           1      |
| vi_ocd / official      | T90      |    1000 |        300 |            0 |    12    |    0.65 |    18.43 |    12.29 |    18.43 |           1      |
| vi_ocd / official      | T90      |    2000 |        300 |            0 |    24    |    0.65 |    36.87 |    24.58 |    36.87 |           1      |
| vi_ocd / official      | T90      |    3000 |        300 |            0 |    36    |    0.65 |    55.3  |    36.87 |    55.3  |           1      |
| vi_ocd / official      | T80      |     500 |         40 |            0 |     0.8  |    0.65 |     1.23 |     0.83 |     1.84 |           0.9635 |
| vi_ocd / official      | T80      |    1000 |         40 |            0 |     1.6  |    0.65 |     2.46 |     1.66 |     3.69 |           1      |
| vi_ocd / official      | T80      |    2000 |         40 |            0 |     3.2  |    0.65 |     4.92 |     3.32 |     7.37 |           1      |
| vi_ocd / official      | T80      |    3000 |         40 |            0 |     4.8  |    0.65 |     7.37 |     4.98 |    11.06 |           1      |
| ag_news / official     | T90      |     500 |     120000 |          200 |  2400    |    4.87 |   493.25 |   493.25 |   673.08 |           1      |
| ag_news / official     | T90      |    1000 |     120000 |          200 |  4800    |    8.87 |   541.41 |   541.41 |   766.08 |           1      |
| ag_news / official     | T90      |    2000 |     120000 |          200 |  9600    |   16.87 |   569.2  |   569.2  |   822.93 |           1      |
| ag_news / official     | T90      |    3000 |     120000 |          200 | 14400    |   24.87 |   579.11 |   579.11 |   843.8  |           1      |
| ag_news / official     | T80      |     500 |        450 |            0 |     9    |    0.87 |    10.4  |     6.93 |    10.4  |           1      |
| ag_news / official     | T80      |    1000 |        450 |            0 |    18    |    0.87 |    20.79 |    13.86 |    20.79 |           1      |
| ag_news / official     | T80      |    2000 |        450 |            0 |    36    |    0.87 |    41.59 |    27.72 |    41.59 |           1      |
| ag_news / official     | T80      |    3000 |        450 |            0 |    54    |    0.87 |    62.38 |    41.59 |    62.38 |           1      |
| sst2 / official        | T90      |     500 |      67349 |          675 |  1346.98 |   14.04 |    95.93 |    95.93 |   141.17 |           1      |
| sst2 / official        | T90      |    1000 |      67349 |          675 |  2693.96 |   27.54 |    97.81 |    97.81 |   145.29 |           1      |
| sst2 / official        | T90      |    2000 |      67349 |          675 |  5387.92 |   54.54 |    98.79 |    98.79 |   147.45 |           1      |
| sst2 / official        | T90      |    3000 |      67349 |          675 |  8081.88 |   81.54 |    99.11 |    99.11 |   148.18 |           1      |
| sst2 / official        | T80      |     500 |        450 |            0 |     9    |    0.54 |    16.62 |    11.08 |    24.93 |           1      |
| sst2 / official        | T80      |    1000 |        450 |            0 |    18    |    0.54 |    33.24 |    22.16 |    49.87 |           1      |
| sst2 / official        | T80      |    2000 |        450 |            0 |    36    |    0.54 |    66.49 |    44.33 |    99.73 |           1      |
| sst2 / official        | T80      |    3000 |        450 |            0 |    54    |    0.54 |    99.73 |    66.49 |   149.6  |           1      |
| vi_sms / dedup_grouped | T90      |     500 |        200 |            0 |     4    |    0.96 |     4.18 |     4.18 |     6.26 |           1      |
| vi_sms / dedup_grouped | T90      |    1000 |        200 |            0 |     8    |    0.96 |     8.35 |     8.35 |    12.53 |           1      |
| vi_sms / dedup_grouped | T90      |    2000 |        200 |            0 |    16    |    0.96 |    16.7  |    16.7  |    25.06 |           1      |
| vi_sms / dedup_grouped | T90      |    3000 |        200 |            0 |    24    |    0.96 |    25.06 |    25.06 |    37.59 |           1      |
| vi_sms / dedup_grouped | T80      |     500 |         60 |            0 |     1.2  |    0.96 |     1.25 |     0.25 |     1.88 |           0.9365 |
| vi_sms / dedup_grouped | T80      |    1000 |         60 |            0 |     2.4  |    0.96 |     2.51 |     0.5  |     3.76 |           0.937  |
| vi_sms / dedup_grouped | T80      |    2000 |         60 |            0 |     4.8  |    0.96 |     5.01 |     1    |     7.52 |           1      |
| vi_sms / dedup_grouped | T80      |    3000 |         60 |            0 |     7.2  |    0.96 |     7.52 |     1.5  |    11.28 |           1      |
| vi_sms / heldout_batch | T90      |     500 |        135 |            0 |     2.7  |    0.96 |     2.82 |     1.88 |     2.82 |           0.9995 |
| vi_sms / heldout_batch | T90      |    1000 |        135 |            0 |     5.4  |    0.96 |     5.64 |     3.76 |     5.64 |           1      |
| vi_sms / heldout_batch | T90      |    2000 |        135 |            0 |    10.8  |    0.96 |    11.28 |     7.52 |    11.28 |           1      |
| vi_sms / heldout_batch | T90      |    3000 |        135 |            0 |    16.2  |    0.96 |    16.91 |    11.28 |    16.91 |           1      |
| vi_sms / heldout_batch | T80      |     500 |         90 |            0 |     1.8  |    0.96 |     1.88 |     0.38 |     2.82 |           0.6005 |
| vi_sms / heldout_batch | T80      |    1000 |         90 |            0 |     3.6  |    0.96 |     3.76 |     0.75 |     5.64 |           0.7415 |
| vi_sms / heldout_batch | T80      |    2000 |         90 |            0 |     7.2  |    0.96 |     7.52 |     1.5  |    11.28 |           1      |
| vi_sms / heldout_batch | T80      |    3000 |         90 |            0 |    10.8  |    0.96 |    11.28 |     2.26 |    16.91 |           1      |
| vsfc_topic / official  | T90      |     500 |      11426 |            0 |   228.52 |    0.75 |   305.07 |   305.07 |   305.07 |           1      |
| vsfc_topic / official  | T90      |    1000 |      11426 |            0 |   457.04 |    0.75 |   610.13 |   610.13 |   610.13 |           1      |
| vsfc_topic / official  | T90      |    2000 |      11426 |            0 |   914.08 |    0.75 |  1220.26 |  1220.26 |  1220.26 |           1      |
| vsfc_topic / official  | T90      |    3000 |      11426 |            0 |  1371.12 |    0.75 |  1830.4  |  1830.4  |  1830.4  |           1      |
| vsfc_topic / official  | T80      |     500 |      11426 |            0 |   228.52 |    0.75 |   305.07 |   305.07 |   305.07 |           1      |
| vsfc_topic / official  | T80      |    1000 |      11426 |            0 |   457.04 |    0.75 |   610.13 |   610.13 |   610.13 |           1      |
| vsfc_topic / official  | T80      |    2000 |      11426 |            0 |   914.08 |    0.75 |  1220.26 |  1220.26 |  1220.26 |           1      |
| vsfc_topic / official  | T80      |    3000 |      11426 |            0 |  1371.12 |    0.75 |  1830.4  |  1830.4  |  1830.4  |           1      |
| vsmec / official       | T90      |     500 |       5548 |            0 |   110.96 |    0.73 |   152.48 |   152.48 |   152.48 |           1      |
| vsmec / official       | T90      |    1000 |       5548 |            0 |   221.92 |    0.73 |   304.95 |   304.95 |   304.95 |           1      |
| vsmec / official       | T90      |    2000 |       5548 |            0 |   443.84 |    0.73 |   609.9  |   609.9  |   609.9  |           1      |
| vsmec / official       | T90      |    3000 |       5548 |            0 |   665.76 |    0.73 |   914.85 |   914.85 |   914.85 |           1      |
| vsmec / official       | T80      |     500 |       5548 |            0 |   110.96 |    0.73 |   152.48 |   152.48 |   152.48 |           1      |
| vsmec / official       | T80      |    1000 |       5548 |            0 |   221.92 |    0.73 |   304.95 |   304.95 |   304.95 |           1      |
| vsmec / official       | T80      |    2000 |       5548 |            0 |   443.84 |    0.73 |   609.9  |   609.9  |   609.9  |           1      |
| vsmec / official       | T80      |    3000 |       5548 |            0 |   665.76 |    0.73 |   914.85 |   914.85 |   914.85 |           1      |
| vihsd / official       | T90      |     500 |      24048 |        24048 |   480.96 |  481.66 |     1    |     1    |    22.71 |           0.049  |
| vihsd / official       | T90      |    1000 |      24048 |        24048 |   961.92 |  962.62 |     1    |     1    |    23.09 |           0.049  |
| vihsd / official       | T90      |    2000 |      24048 |        24048 |  1923.84 | 1924.54 |     1    |     1    |    23.29 |           0.049  |
| vihsd / official       | T90      |    3000 |      24048 |        24048 |  2885.76 | 2886.46 |     1    |     1    |    23.35 |           0.049  |
| vihsd / official       | T80      |     500 |      24048 |            0 |   480.96 |    0.7  |   689.39 |   689.39 |   689.39 |           1      |
| vihsd / official       | T80      |    1000 |      24048 |            0 |   961.92 |    0.7  |  1378.79 |  1378.79 |  1378.79 |           1      |
| vihsd / official       | T80      |    2000 |      24048 |            0 |  1923.84 |    0.7  |  2757.57 |  2757.57 |  2757.57 |           1      |
| vihsd / official       | T80      |    3000 |      24048 |            0 |  2885.76 |    0.7  |  4136.36 |  4136.36 |  4136.36 |           1      |
| banking77 / official   | T90      |     500 |      10003 |        10003 |   200.06 |  201.12 |     0.99 |     0.99 |     0.99 |           0      |
| banking77 / official   | T90      |    1000 |      10003 |        10003 |   400.12 |  401.18 |     1    |     1    |     1    |           0      |
| banking77 / official   | T90      |    2000 |      10003 |        10003 |   800.24 |  801.3  |     1    |     1    |     1    |           0      |
| banking77 / official   | T90      |    3000 |      10003 |        10003 |  1200.36 | 1201.42 |     1    |     1    |     1    |           0      |
| banking77 / official   | T80      |     500 |      10003 |        10003 |   200.06 |  201.12 |     0.99 |     0.99 |     0.99 |           0      |
| banking77 / official   | T80      |    1000 |      10003 |        10003 |   400.12 |  401.18 |     1    |     1    |     1    |           0      |
| banking77 / official   | T80      |    2000 |      10003 |        10003 |   800.24 |  801.3  |     1    |     1    |     1    |           0      |
| banking77 / official   | T80      |    3000 |      10003 |        10003 |  1200.36 | 1201.42 |     1    |     1    |     1    |           0      |
| dbpedia14 / official   | T90      |     500 |     112000 |            0 |  2240    |    1.14 |  1968.92 |  1968.92 |  1968.92 |           1      |
| dbpedia14 / official   | T90      |    1000 |     112000 |            0 |  4480    |    1.14 |  3937.83 |  3937.83 |  3937.83 |           1      |
| dbpedia14 / official   | T90      |    2000 |     112000 |            0 |  8960    |    1.14 |  7875.67 |  7875.67 |  7875.67 |           1      |
| dbpedia14 / official   | T90      |    3000 |     112000 |            0 | 13440    |    1.14 | 11813.5  | 11813.5  | 11813.5  |           1      |
| dbpedia14 / official   | T80      |     500 |        450 |            0 |     9    |    1.14 |     7.91 |     7.91 |    11.87 |           1      |
| dbpedia14 / official   | T80      |    1000 |        450 |            0 |    18    |    1.14 |    15.82 |    15.82 |    23.73 |           1      |
| dbpedia14 / official   | T80      |    2000 |        450 |            0 |    36    |    1.14 |    31.64 |    31.64 |    47.46 |           1      |
| dbpedia14 / official   | T80      |    3000 |        450 |            0 |    54    |    1.14 |    47.46 |    47.46 |    71.2  |           1      |

## LLM unit costs (mean of Opus 5.5 and GPT-6.2-Astra)

| dataset    |   one write ($) |   label 500-text pool ($) |   pool label accuracy, opus |   pool label accuracy, astra |
|:-----------|----------------:|--------------------------:|----------------------------:|-----------------------------:|
| vi_sms     |           0.23  |                     0.728 |                       0.984 |                        0.988 |
| vi_ocd     |           0.158 |                     0.493 |                       0.944 |                        0.944 |
| ag_news    |           0.233 |                     0.632 |                       0.93  |                        0.92  |
| sst2       |           0.221 |                     0.32  |                       0.95  |                        0.944 |
| vsfc_topic |           0.388 |                     0.361 |                       0.868 |                        0.872 |
| vsmec      |           0.38  |                     0.348 |                       0.694 |                        0.666 |
| vihsd      |           0.326 |                     0.372 |                       0.852 |                        0.86  |
| banking77  |           0.656 |                     0.401 |                       0.872 |                        0.882 |
| dbpedia14  |           0.454 |                     0.684 |                       0.994 |                        0.994 |

## Cost to reach the target (main price)

Cell: total $ (human labels needed). First crossing on the dense grid, no interpolation.

| dataset / split        | target      | A                     | B                    | C                     | B+C                  | S                    |
|:-----------------------|:------------|:----------------------|:---------------------|:----------------------|:---------------------|:---------------------|
| vi_sms / official      | T90 = 0.824 | $8.00 (200 labels)    | $12.23 (300 labels)  | $0.73 (0 labels)      | $0.96 (0 labels)     | $12.23 (300 labels)  |
| vi_sms / official      | T80 = 0.733 | $3.60 (90 labels)     | $3.83 (90 labels)    | $0.73 (0 labels)      | $0.96 (0 labels)     | $3.83 (90 labels)    |
| vi_ocd / official      | T90 = 0.808 | $12.00 (300 labels)   | $5.56 (135 labels)   | $0.49 (0 labels)      | $0.65 (0 labels)     | $5.56 (135 labels)   |
| vi_ocd / official      | T80 = 0.718 | $1.60 (40 labels)     | $0.16 (0 labels)     | $0.49 (0 labels)      | $0.65 (0 labels)     | $0.88 (18 labels)    |
| ag_news / official     | T90 = 0.796 | $4800.00 (all labels) | $41.19 (1024 labels) | $4800.63 (all labels) | $8.87 (200 labels)   | $41.19 (1024 labels) |
| ag_news / official     | T80 = 0.707 | $18.00 (450 labels)   | $0.23 (0 labels)     | $0.63 (0 labels)      | $0.87 (0 labels)     | $0.95 (18 labels)    |
| sst2 / official        | T90 = 0.703 | $2693.96 (all labels) | $27.22 (675 labels)  | $2694.28 (all labels) | $27.54 (675 labels)  | $41.18 (1024 labels) |
| sst2 / official        | T80 = 0.625 | $18.00 (450 labels)   | $0.22 (0 labels)     | $12.32 (300 labels)   | $0.54 (0 labels)     | $1.82 (40 labels)    |
| vi_sms / dedup_grouped | T90 = 0.847 | $8.00 (200 labels)    | $8.23 (200 labels)   | $0.73 (0 labels)      | $0.96 (0 labels)     | $8.23 (200 labels)   |
| vi_sms / dedup_grouped | T80 = 0.753 | $2.40 (60 labels)     | $0.55 (8 labels)     | $0.73 (0 labels)      | $0.96 (0 labels)     | $2.63 (60 labels)    |
| vi_sms / heldout_batch | T90 = 0.844 | $5.40 (135 labels)    | $80.47 (all labels)  | $0.73 (0 labels)      | $0.96 (0 labels)     | $8.23 (200 labels)   |
| vi_sms / heldout_batch | T80 = 0.751 | $3.60 (90 labels)     | $2.63 (60 labels)    | $0.73 (0 labels)      | $0.96 (0 labels)     | $1.83 (40 labels)    |
| vsfc_topic / official  | T90 = 0.651 | $457.04 (all labels)  | $0.39 (0 labels)     | $457.40 (all labels)  | $0.75 (0 labels)     | not reached          |
| vsfc_topic / official  | T80 = 0.578 | $457.04 (all labels)  | $0.39 (0 labels)     | $457.40 (all labels)  | $0.75 (0 labels)     | not reached          |
| vsmec / official       | T90 = 0.357 | $221.92 (all labels)  | $0.38 (0 labels)     | $222.27 (all labels)  | $0.73 (0 labels)     | not reached          |
| vsmec / official       | T80 = 0.317 | $221.92 (all labels)  | $0.38 (0 labels)     | $222.27 (all labels)  | $0.73 (0 labels)     | not reached          |
| vihsd / official       | T90 = 0.547 | $961.92 (all labels)  | $962.25 (all labels) | $962.29 (all labels)  | $962.62 (all labels) | not reached          |
| vihsd / official       | T80 = 0.486 | $961.92 (all labels)  | $0.33 (0 labels)     | $962.29 (all labels)  | $0.70 (0 labels)     | not reached          |
| banking77 / official   | T90 = 0.794 | $400.12 (all labels)  | $400.78 (all labels) | $400.52 (all labels)  | $401.18 (all labels) | not reached          |
| banking77 / official   | T80 = 0.705 | $400.12 (all labels)  | $400.78 (all labels) | $400.52 (all labels)  | $401.18 (all labels) | not reached          |
| dbpedia14 / official   | T90 = 0.865 | $4480.00 (all labels) | $0.45 (0 labels)     | $4480.68 (all labels) | $1.14 (0 labels)     | not reached          |
| dbpedia14 / official   | T80 = 0.769 | $18.00 (450 labels)   | $0.45 (0 labels)     | $12.68 (300 labels)   | $1.14 (0 labels)     | $18.45 (450 labels)  |

## Cheapest strategy to T90 at each label price

| dataset / split        | 500         | 1000        | 2000         | 3000         |
|:-----------------------|:------------|:------------|:-------------|:-------------|
| ag_news / official     | B+C ($4.87) | B+C ($8.87) | B+C ($16.87) | B+C ($24.87) |
| banking77 / official   | A ($200.06) | A ($400.12) | A ($800.24)  | A ($1200.36) |
| dbpedia14 / official   | B ($0.45)   | B ($0.45)   | B ($0.45)    | B ($0.45)    |
| sst2 / official        | B ($13.72)  | B ($27.22)  | B ($54.22)   | B ($81.22)   |
| vi_ocd / official      | C ($0.49)   | C ($0.49)   | C ($0.49)    | C ($0.49)    |
| vi_sms / dedup_grouped | C ($0.73)   | C ($0.73)   | C ($0.73)    | C ($0.73)    |
| vi_sms / heldout_batch | C ($0.73)   | C ($0.73)   | C ($0.73)    | C ($0.73)    |
| vi_sms / official      | C ($0.73)   | C ($0.73)   | C ($0.73)    | C ($0.73)    |
| vihsd / official       | A ($480.96) | A ($961.92) | A ($1923.84) | A ($2885.76) |
| vsfc_topic / official  | B ($0.39)   | B ($0.39)   | B ($0.39)    | B ($0.39)    |
| vsmec / official       | B ($0.38)   | B ($0.38)   | B ($0.38)    | B ($0.38)    |

## Value of one write, in human labels

Extra labels the random start needs to match the written start's mean F1 at that budget.

| dataset / split        | at 8   | at 18   | at 40   | at 90   | at 200   |
|:-----------------------|:-------|:--------|:--------|:--------|:---------|
| vi_sms / official      | 19     | 22      | 20      | 0       | 0        |
| vi_ocd / official      | 127    | 117     | 160     | 210     | 100      |
| ag_news / official     | 667    | 657     | 635     | 585     | 824      |
| sst2 / official        | 667    | 657     | 635     | 934     | ≥ 824    |
| vi_sms / dedup_grouped | 82     | 72      | 50      | 45      | 0        |
| vi_sms / heldout_batch | 4      | 0       | 0       | 0       | 0        |
| vsfc_topic / official  | ≥ 1016 | ≥ 1006  | ≥ 984   | ≥ 934   | ≥ 824    |
| vsmec / official       | ≥ 1016 | ≥ 1006  | ≥ 984   | ≥ 934   | ≥ 824    |
| vihsd / official       | ≥ 1016 | ≥ 1006  | ≥ 984   | ≥ 934   | ≥ 824    |
| banking77 / official   | ≥ 1016 | ≥ 1006  | ≥ 984   | ≥ 934   | ≥ 824    |
| dbpedia14 / official   | ≥ 1016 | ≥ 1006  | ≥ 984   | ≥ 934   | ≥ 824    |

## Break-even volume against direct LLM classification (D)

D pays per message forever; the BoW model costs ≈0 per message after it is built. Volume above which building B is cheaper than running D, when B gets within 0.02 macro-F1 of D. Note: on Banking77, only 74 of 77 classes occur in the 200-text sample (`0.868` averages over present classes; `0.834` over all 77 classes with 0 for absent ones).

| dataset / split        | D macro-F1 (200 sample)        |   best BoW macro-F1 (any strategy, any budget) |   D $ per 1,000 msgs | break-even volume vs B                       |   cheapest T90 build, in D messages |
|:-----------------------|:-------------------------------|-----------------------------------------------:|---------------------:|:---------------------------------------------|------------------------------------:|
| vi_sms / official      | 0.921                          |                                          0.916 |                1.485 | B never gets within 0.02 of D (B best 0.884) |                                 490 |
| vi_ocd / official      | 0.94                           |                                          0.898 |                1.2   | B never gets within 0.02 of D (B best 0.891) |                                 410 |
| ag_news / official     | 0.919                          |                                          0.884 |                1.185 | B never gets within 0.02 of D (B best 0.879) |                               7,483 |
| sst2 / official        | 0.937                          |                                          0.781 |                0.892 | B never gets within 0.02 of D (B best 0.766) |                              30,524 |
| vi_sms / heldout_batch | 0.986                          |                                          0.938 |                1.443 | B never gets within 0.02 of D (B best 0.880) |                                 504 |
| vsfc_topic / official  | 0.76                           |                                          0.732 |                0.901 | B never gets within 0.02 of D (B best 0.732) |                                 430 |
| vsmec / official       | 0.663                          |                                          0.436 |                0.957 | B never gets within 0.02 of D (B best 0.436) |                                 397 |
| vihsd / official       | 0.613                          |                                          0.608 |                0.8   | B never gets within 0.02 of D (B best 0.582) |                           1,203,050 |
| banking77 / official   | 0.868 (74/77 cls; all-C 0.834) |                                          0.882 |                0.952 | 421,096 messages (B: all labels, $400.78)    |                             420,407 |
| dbpedia14 / official   | 0.983                          |                                          0.962 |                1.49  | B never gets within 0.02 of D (B best 0.962) |                                 305 |

![cost curves](figures/cost_curves.png)

## Rule S: how often it picked the written start

Note (logged in `docs/PREREG.md` after review): on all five extension datasets (`banking77`, `dbpedia14`, `vihsd`, `vsfc_topic`, `vsmec`), the rarest class in the first 16 stratified labels has 0 or 1 example on every seed (`k < 2`), so `_select_written()` could not run stratified CV and defaulted to `random` (`0% written`). Rule S conclusions therefore apply only to the original six panels.

|                             | rule S choice   |
|:----------------------------|:----------------|
| ('ag_news', 'official')     | 98% written     |
| ('banking77', 'official')   | 0% written      |
| ('dbpedia14', 'official')   | 0% written      |
| ('sst2', 'official')        | 75% written     |
| ('vi_ocd', 'official')      | 90% written     |
| ('vi_sms', 'dedup_grouped') | 58% written     |
| ('vi_sms', 'heldout_batch') | 80% written     |
| ('vi_sms', 'official')      | 82% written     |
| ('vihsd', 'official')       | 0% written      |
| ('vsfc_topic', 'official')  | 0% written      |
| ('vsmec', 'official')       | 0% written      |
