# Part 3: prospective tests proposed by outside reviewers

Rules registered in `docs/PREREG.md` (part 3) before any of these runs. Every verdict is reported.

| test   | claim                                                                          | verdict   |
|:-------|:-------------------------------------------------------------------------------|:----------|
| T1     | Random start reaches T90 by 2,048 labels (cost ratios partly grid artefacts)   | **PASS**  |
| T2     | Written start beats a class-name-only start                                    | **PASS**  |
| T3     | A gentle schedule lets labels improve on the draft                             | **PASS**  |
| T4     | Untuned written start beats the best-tuned random start (15 cells)             | **PASS**  |
| T4b    | Low-label gain survives up to 16× more optimisation for random                 | **PASS**  |
| T5     | Written start beats TF-IDF over 8–512 labels on the new datasets               | **PASS**  |
| T5b    | Written start beats both TF-IDF models at 256 labels                           | **PASS**  |
| T6     | Written network is more than an additive keyword table                         | **FAIL**  |
| T7     | Supervision teaches useful links the writer never wrote                        | **PASS**  |
| T8     | Mixing written starts into an all-label ensemble beats an all-random ensemble  | **FAIL**  |
| T9     | Zero-label written model beats few-shot fine-tuned encoders (16 and 64 labels) | **FAIL**  |

## T1. Pinning the T90 crossing (R2)

Pass rule: the first budget whose mean reaches T90 is ≤ 2,048 on VSFC topic, VSMEC and AG News; SST-2 has no prediction.

| dataset    | schedule   |   T90 |   first crossing | mean (share of seeds ≥ T90) at ≥1,024                                                                                 |
|:-----------|:-----------|------:|-----------------:|:----------------------------------------------------------------------------------------------------------------------|
| vsfc_topic | 4×         | 0.651 |             1536 | 1024: 0.642 (20%), 1536: 0.658 (60%), 2048: 0.678 (80%), 3072: 0.696 (100%), 4096: 0.707 (100%)                       |
| vsmec      | 4×         | 0.357 |             1536 | 1024: 0.350 (40%), 1536: 0.362 (60%), 2048: 0.399 (100%), 3072: 0.449 (100%), 4096: 0.452 (100%)                      |
| ag_news    | frozen     | 0.796 |             2048 | 1024: 0.784 (30%), 1536: 0.793 (60%), 2048: 0.813 (100%), 4096: 0.838 (100%), 8192: 0.848 (100%), 16384: 0.855 (100%) |
| sst2       | frozen     | 0.703 |             2048 | 1024: 0.673 (0%), 1536: 0.694 (30%), 2048: 0.715 (80%), 4096: 0.751 (100%), 8192: 0.764 (100%), 16384: 0.770 (100%)   |

Verdict: **PASS**

## T2. Class-name control (R2)

Pass rule: paired CI of written − name_init > 0 at 0 and 8 labels on all three datasets, and the mean at 8 labels ≥ 0.10 on at least two.

| dataset   |   budget |   name_init F1 |   written F1 | written − name_init     |
|:----------|---------:|---------------:|-------------:|:------------------------|
| ag_news   |        0 |          0.258 |        0.75  | +0.492 [+0.483, +0.501] |
| ag_news   |        8 |          0.284 |        0.741 | +0.458 [+0.437, +0.477] |
| ag_news   |       64 |          0.52  |        0.744 | +0.224 [+0.202, +0.250] |
| ag_news   |      512 |          0.694 |        0.79  | +0.095 [+0.066, +0.131] |
| dbpedia14 |        0 |          0.277 |        0.887 | +0.610 [+0.594, +0.625] |
| dbpedia14 |        8 |          0.372 |        0.886 | +0.515 [+0.492, +0.538] |
| dbpedia14 |       64 |          0.596 |        0.889 | +0.293 [+0.264, +0.321] |
| dbpedia14 |      512 |          0.783 |        0.902 | +0.118 [+0.099, +0.140] |
| banking77 |        0 |          0.3   |        0.596 | +0.295 [+0.292, +0.299] |
| banking77 |        8 |          0.267 |        0.589 | +0.321 [+0.309, +0.335] |
| banking77 |       64 |          0.373 |        0.609 | +0.235 [+0.227, +0.244] |
| banking77 |      512 |          0.505 |        0.668 | +0.162 [+0.156, +0.168] |

Verdict: **PASS** (datasets with mean ≥ 0.10 at 8 labels: 3 of 3)

## T3. Gentle schedule: do labels improve on the draft? (R2)

Written start trained with lr × 0.1 and 4× steps (`p3_gentle`); secondary, descriptive: only the output layer trained, 4× steps (`p3_headonly_x4`). Each cell: paired difference from the same write and seed at 0 labels, mean over writes, 95% seed CI.

Pass rule: CI > 0 at 64 labels on ≥ 5 of the 8 non-SMS panels, and no non-SMS panel with CI < 0 at 16 labels.

|                                              | 16                      | 64                      | 256                     |
|:---------------------------------------------|:------------------------|:------------------------|:------------------------|
| ('p3_gentle', 'ag_news / official')          | +0.001 [-0.000, +0.003] | +0.009 [+0.007, +0.011] | +0.024 [+0.023, +0.025] |
| ('p3_gentle', 'banking77 / official')        | +0.002 [-0.001, +0.004] | +0.014 [+0.012, +0.016] | +0.036 [+0.034, +0.038] |
| ('p3_gentle', 'dbpedia14 / official')        | +0.001 [+0.001, +0.001] | +0.004 [+0.003, +0.004] | +0.008 [+0.007, +0.008] |
| ('p3_gentle', 'sst2 / official')             | -0.002 [-0.009, +0.004] | -0.002 [-0.004, +0.001] | +0.012 [+0.008, +0.015] |
| ('p3_gentle', 'vi_ocd / official')           | +0.010 [+0.008, +0.012] | +0.024 [+0.019, +0.029] | +0.035 [+0.032, +0.040] |
| ('p3_gentle', 'vi_sms / dedup_grouped')      | +0.066 [+0.060, +0.072] | +0.107 [+0.101, +0.112] | +0.146 [+0.143, +0.150] |
| ('p3_gentle', 'vi_sms / heldout_batch')      | +0.083 [+0.061, +0.105] | +0.178 [+0.157, +0.199] | +0.248 [+0.232, +0.261] |
| ('p3_gentle', 'vi_sms / official')           | +0.054 [+0.041, +0.066] | +0.116 [+0.101, +0.131] | +0.187 [+0.179, +0.196] |
| ('p3_gentle', 'vihsd / official')            | +0.003 [+0.002, +0.004] | +0.004 [+0.002, +0.005] | +0.004 [+0.002, +0.006] |
| ('p3_gentle', 'vsfc_topic / official')       | +0.001 [-0.002, +0.003] | +0.001 [-0.001, +0.004] | +0.003 [+0.001, +0.005] |
| ('p3_gentle', 'vsmec / official')            | -0.001 [-0.003, +0.001] | -0.003 [-0.004, -0.002] | +0.001 [-0.000, +0.003] |
| ('p3_headonly_x4', 'ag_news / official')     | -0.009 [-0.011, -0.008] | -0.004 [-0.006, -0.002] | +0.001 [-0.000, +0.002] |
| ('p3_headonly_x4', 'banking77 / official')   | -0.048 [-0.054, -0.042] | -0.004 [-0.009, +0.001] | +0.048 [+0.044, +0.052] |
| ('p3_headonly_x4', 'dbpedia14 / official')   | -0.005 [-0.006, -0.004] | -0.001 [-0.003, +0.001] | +0.004 [+0.003, +0.006] |
| ('p3_headonly_x4', 'sst2 / official')        | -0.010 [-0.021, -0.002] | -0.008 [-0.011, -0.005] | -0.006 [-0.008, -0.005] |
| ('p3_headonly_x4', 'vi_ocd / official')      | -0.006 [-0.012, +0.000] | +0.002 [-0.004, +0.007] | +0.001 [-0.002, +0.003] |
| ('p3_headonly_x4', 'vi_sms / dedup_grouped') | +0.049 [+0.036, +0.060] | +0.050 [+0.043, +0.057] | +0.050 [+0.046, +0.053] |
| ('p3_headonly_x4', 'vi_sms / heldout_batch') | +0.054 [+0.032, +0.081] | +0.085 [+0.058, +0.107] | +0.088 [+0.064, +0.112] |
| ('p3_headonly_x4', 'vi_sms / official')      | +0.045 [+0.033, +0.057] | +0.042 [+0.031, +0.054] | +0.028 [+0.023, +0.033] |
| ('p3_headonly_x4', 'vihsd / official')       | -0.006 [-0.009, -0.002] | +0.001 [-0.002, +0.004] | +0.004 [+0.001, +0.007] |
| ('p3_headonly_x4', 'vsfc_topic / official')  | -0.015 [-0.023, -0.006] | -0.009 [-0.014, -0.005] | -0.008 [-0.010, -0.005] |
| ('p3_headonly_x4', 'vsmec / official')       | -0.008 [-0.011, -0.005] | -0.005 [-0.008, -0.002] | -0.004 [-0.007, -0.001] |

Verdict: **PASS** (non-SMS panels with CI > 0 at 64: 5 of 8; CI < 0 at 16: none)

## T4. Written start vs the best-tuned random start (R2)

Random start over 18 configurations (lr × {1/3, 1, 10/3}, steps × {1, 4, 16}, class weighting off/on); the oracle is the configuration with the best mean test F1 per dataset and budget. Written start: frozen schedule, untuned.

Pass rule: paired CI > 0 in all 15 cells (E5 × 16/64/256).

| dataset    |   budget | oracle random config   |   oracle random F1 |   written F1 | written − oracle                        | written − fixed lr3.333333_x16_cwon   |
|:-----------|---------:|:-----------------------|-------------------:|-------------:|:----------------------------------------|:--------------------------------------|
| banking77  |       16 | lr0.333333_x4_cwoff    |              0.035 |        0.585 | +0.551 [+0.546, +0.556]                 | +0.553 [+0.547, +0.558]               |
| banking77  |       64 | lr1_x16_cwoff          |              0.182 |        0.609 | +0.427 [+0.417, +0.438]                 | +0.439 [+0.433, +0.446]               |
| banking77  |      256 | lr1_x16_cwon           |              0.41  |        0.653 | +0.243 [+0.235, +0.252]                 | +0.249 [+0.241, +0.257]               |
| banking77  |     1024 | lr1_x4_cwoff           |              0.691 |        0.68  | -0.011 [-0.018, -0.004] (no prediction) | -0.008 [-0.015, -0.002]               |
| dbpedia14  |       16 | lr1_x16_cwon           |              0.338 |        0.887 | +0.549 [+0.536, +0.561]                 | +0.551 [+0.537, +0.567]               |
| dbpedia14  |       64 | lr3.333333_x16_cwon    |              0.648 |        0.889 | +0.241 [+0.222, +0.261]                 | +0.241 [+0.222, +0.261]               |
| dbpedia14  |      256 | lr3.333333_x16_cwon    |              0.808 |        0.898 | +0.090 [+0.079, +0.100]                 | +0.090 [+0.079, +0.100]               |
| dbpedia14  |     1024 | lr1_x4_cwoff           |              0.901 |        0.905 | +0.004 [+0.002, +0.005] (no prediction) | +0.016 [+0.013, +0.018]               |
| vihsd      |       16 | lr0.333333_x4_cwon     |              0.325 |        0.534 | +0.210 [+0.197, +0.221]                 | +0.271 [+0.232, +0.319]               |
| vihsd      |       64 | lr3.333333_x1_cwon     |              0.353 |        0.527 | +0.174 [+0.166, +0.181]                 | +0.204 [+0.188, +0.220]               |
| vihsd      |      256 | lr3.333333_x16_cwoff   |              0.397 |        0.52  | +0.123 [+0.116, +0.131]                 | +0.137 [+0.128, +0.146]               |
| vihsd      |     1024 | lr1_x16_cwon           |              0.472 |        0.537 | +0.065 [+0.056, +0.074] (no prediction) | +0.072 [+0.063, +0.081]               |
| vsfc_topic |       16 | lr3.333333_x1_cwon     |              0.387 |        0.656 | +0.269 [+0.245, +0.288]                 | +0.278 [+0.262, +0.291]               |
| vsfc_topic |       64 | lr3.333333_x1_cwon     |              0.49  |        0.651 | +0.162 [+0.140, +0.188]                 | +0.180 [+0.154, +0.208]               |
| vsfc_topic |      256 | lr3.333333_x16_cwon    |              0.597 |        0.654 | +0.057 [+0.045, +0.069]                 | +0.057 [+0.045, +0.069]               |
| vsfc_topic |     1024 | lr3.333333_x1_cwon     |              0.673 |        0.674 | +0.001 [-0.004, +0.005] (no prediction) | +0.013 [-0.001, +0.029]               |
| vsmec      |       16 | lr1_x4_cwon            |              0.173 |        0.393 | +0.220 [+0.208, +0.232]                 | +0.222 [+0.202, +0.241]               |
| vsmec      |       64 | lr1_x16_cwon           |              0.22  |        0.392 | +0.172 [+0.160, +0.185]                 | +0.173 [+0.159, +0.186]               |
| vsmec      |      256 | lr3.333333_x16_cwon    |              0.284 |        0.4   | +0.116 [+0.102, +0.130]                 | +0.116 [+0.102, +0.130]               |
| vsmec      |     1024 | lr3.333333_x1_cwon     |              0.388 |        0.408 | +0.020 [+0.013, +0.027] (no prediction) | +0.042 [+0.033, +0.050]               |

Best single fixed configuration over the 15 cells: `lr3.333333_x16_cwon`.

Verdict: **PASS** (15 of 15 cells with CI > 0)

## T4b. Written start vs random given up to 16× more optimisation (R1)

Seeds 20–39. Δ per seed = written (mean over writes, frozen schedule) − the best of that seed's random runs at 1×, 4× and 16× steps, averaged over budgets 64 and 256.

Pass rule: pooled mean ≥ 0.030, R1 lower bound > 0, dataset mean > 0 on ≥ 4 of 5.

| dataset    |   Δ at 64 |   Δ at 256 |   Δ (mean of both) |
|:-----------|----------:|-----------:|-------------------:|
| banking77  |     0.426 |      0.246 |              0.336 |
| dbpedia14  |     0.266 |      0.088 |              0.177 |
| vihsd      |     0.188 |      0.141 |              0.165 |
| vsfc_topic |     0.189 |      0.073 |              0.131 |
| vsmec      |     0.185 |      0.119 |              0.152 |

Pooled mean +0.192, lower bound (0.05/6 quantile) +0.187, positive on 5 of 5. Verdict: **PASS**

## T5. Written start vs TF-IDF on the new datasets (R2)

Area under the learning curve over 8–512 labels (log2 axis, trapezoid rule, divided by the axis length). TF-IDF+LR and +NB with the frozen settings; full tables in `reports/p3_baselines_ext.md`.

Pass rule: (i) paired CI of area(written) − area(best classic) > 0 on all five, and (ii) written@0 ≥ best classic@256 on ≥ 4 of 5.

| dataset    |   area written |   area LR |   area NB | written − best classic   |   written@0 |   best classic@256 |
|:-----------|---------------:|----------:|----------:|:-------------------------|------------:|-------------------:|
| banking77  |          0.615 |     0.197 |     0.212 | +0.403 [+0.399, +0.407]  |       0.596 |              0.42  |
| dbpedia14  |          0.891 |     0.514 |     0.591 | +0.300 [+0.292, +0.309]  |       0.887 |              0.852 |
| vihsd      |          0.528 |     0.3   |     0.341 | +0.187 [+0.184, +0.190]  |       0.532 |              0.383 |
| vsfc_topic |          0.655 |     0.332 |     0.452 | +0.203 [+0.190, +0.215]  |       0.663 |              0.559 |
| vsmec      |          0.395 |     0.172 |     0.22  | +0.175 [+0.167, +0.182]  |       0.399 |              0.27  |

(i) holds; (ii) 5 of 5. Verdict: **PASS**

## T5b. Written vs both TF-IDF models at 256 labels (R1)

Seeds 20–39; Δ per seed = written (mean over writes) − max(LR, NB) on the same seed.

Pass rule: pooled mean ≥ 0.020, R1 lower bound > 0, dataset mean > 0 on ≥ 4 of 5.

| dataset    |   written@256 |   max(LR, NB)@256 |     Δ |
|:-----------|--------------:|------------------:|------:|
| banking77  |         0.649 |             0.421 | 0.228 |
| dbpedia14  |         0.895 |             0.854 | 0.042 |
| vihsd      |         0.523 |             0.381 | 0.142 |
| vsfc_topic |         0.655 |             0.559 | 0.096 |
| vsmec      |         0.404 |             0.282 | 0.122 |

Pooled mean +0.126, lower bound +0.123, positive on 5 of 5. Verdict: **PASS**

## T6. Is the written network more than an additive keyword table? (R1)

0 labels; weight-noise seeds 20–39. The additive table K has exactly the network's response to every single feature.

Pass rule: pooled gain ≥ 0.015, write-level lower bound > 0, dataset mean > 0 on ≥ 3 of 5.

| dataset    |   network F1 |   additive F1 |   network − additive | per-write range   |
|:-----------|-------------:|--------------:|---------------------:|:------------------|
| banking77  |        0.596 |         0.562 |               0.0334 | +0.0025 … +0.0866 |
| dbpedia14  |        0.887 |         0.884 |               0.0025 | -0.0013 … +0.0067 |
| vihsd      |        0.532 |         0.514 |               0.0182 | +0.0005 … +0.0386 |
| vsfc_topic |        0.663 |         0.661 |               0.0016 | -0.0047 … +0.0071 |
| vsmec      |        0.399 |         0.397 |               0.0019 | -0.0019 … +0.0068 |

Pooled gain +0.0115, lower bound +0.0083, positive on 5 of 5. Verdict: **FAIL**

## T7. Does supervision teach links the writer never wrote? (R1)

512 labels, 4× steps, seeds 20–39. `support_only` keeps the unwritten first-layer entries at their starting values.

Pass rule: pooled mean ≥ 0.010, R1 lower bound > 0, positive on ≥ 2 of 3.

| dataset    |   written |   support_only |      Δ |
|:-----------|----------:|---------------:|-------:|
| ag_news    |     0.779 |          0.758 | 0.0207 |
| banking77  |     0.694 |          0.664 | 0.0307 |
| vsfc_topic |     0.671 |          0.658 | 0.0134 |

Pooled mean +0.0216, lower bound +0.0192, positive on 3 of 3. Verdict: **PASS**

## T8. Ensembles after training with all labels (R2)

Frozen schedule, all labels, official splits. Uniform probability averaging. 95% CI from 2,000 bootstrap draws over test examples.

Pass rule: CI > 0 on ≥ 5 of 9 panels and CI < 0 on none.

| dataset    |   mixed (6 written + 6 random) |   12 random | mixed − random             |
|:-----------|-------------------------------:|------------:|:---------------------------|
| vi_sms     |                         0.9002 |      0.9175 | -0.0172 [-0.0321, -0.0040] |
| vi_ocd     |                         0.9035 |      0.8962 | +0.0073 [-0.0053, +0.0200] |
| sst2       |                         0.7829 |      0.7911 | -0.0083 [-0.0229, +0.0066] |
| ag_news    |                         0.887  |      0.8881 | -0.0011 [-0.0036, +0.0016] |
| vsfc_topic |                         0.7337 |      0.724  | +0.0097 [-0.0036, +0.0230] |
| vsmec      |                         0.4413 |      0.4179 | +0.0234 [-0.0089, +0.0575] |
| vihsd      |                         0.6069 |      0.6124 | -0.0055 [-0.0163, +0.0047] |
| banking77  |                         0.8954 |      0.8899 | +0.0055 [-0.0007, +0.0119] |
| dbpedia14  |                         0.9645 |      0.964  | +0.0005 [-0.0007, +0.0016] |

Verdict: **FAIL** (CI > 0 on 0 of 9; CI < 0 on 1)

Secondary, descriptive: at 64 labels, the ensemble of the 6 writes vs the mean single written model (per label seed, 95% seed CI).

| dataset    |   6-write ensemble @64 |   mean single write @64 | ensemble − single       |
|:-----------|-----------------------:|------------------------:|:------------------------|
| vi_sms     |                  0.698 |                   0.699 | -0.001 [-0.010, +0.009] |
| vi_ocd     |                  0.82  |                   0.803 | +0.017 [+0.011, +0.023] |
| sst2       |                  0.679 |                   0.659 | +0.020 [+0.017, +0.022] |
| ag_news    |                  0.776 |                   0.744 | +0.032 [+0.029, +0.034] |
| vsfc_topic |                  0.643 |                   0.651 | -0.008 [-0.012, -0.005] |
| vsmec      |                  0.44  |                   0.392 | +0.048 [+0.042, +0.053] |
| vihsd      |                  0.544 |                   0.527 | +0.017 [+0.015, +0.020] |
| banking77  |                  0.652 |                   0.609 | +0.043 [+0.041, +0.045] |
| dbpedia14  |                  0.903 |                   0.889 | +0.014 [+0.014, +0.015] |

## T9. Zero-label written model vs few-shot fine-tuned encoders (R2)

DistilBERT (English) and PhoBERT-base-v2 (Vietnamese, `pyvi` segmentation); fixed recipe in `docs/PREREG.md`; seeds 0–4 on the same label samples. 95% seed CI.

Pass rule: written@0 − encoder@b has CI > 0 on ≥ 7 of 9 datasets at 16 labels and ≥ 5 of 9 at 64.

| dataset    |   budget |   encoder F1 |   written@0 | written@0 − encoder     |   written@b | written@b − encoder     |
|:-----------|---------:|-------------:|------------:|:------------------------|------------:|:------------------------|
| vi_sms     |       16 |        0.742 |       0.583 | -0.159 [-0.180, -0.128] |       0.685 | -0.056 [-0.073, -0.036] |
| vi_sms     |       64 |        0.792 |       0.583 | -0.210 [-0.254, -0.156] |       0.717 | -0.075 [-0.134, -0.017] |
| vi_sms     |      256 |        0.886 |       0.583 | -0.304 [-0.318, -0.288] |       0.83  | -0.056 [-0.077, -0.035] |
| vi_ocd     |       16 |        0.772 |       0.773 | +0.001 [-0.041, +0.045] |       0.786 | +0.014 [-0.029, +0.057] |
| vi_ocd     |       64 |        0.863 |       0.773 | -0.090 [-0.105, -0.069] |       0.808 | -0.055 [-0.071, -0.039] |
| vi_ocd     |      256 |        0.907 |       0.773 | -0.134 [-0.139, -0.129] |       0.828 | -0.080 [-0.088, -0.073] |
| sst2       |       16 |        0.565 |       0.682 | +0.118 [+0.020, +0.214] |       0.65  | +0.085 [-0.020, +0.178] |
| sst2       |       64 |        0.762 |       0.682 | -0.080 [-0.107, -0.048] |       0.658 | -0.105 [-0.133, -0.077] |
| sst2       |      256 |        0.816 |       0.682 | -0.133 [-0.142, -0.125] |       0.682 | -0.134 [-0.147, -0.125] |
| ag_news    |       16 |        0.722 |       0.75  | +0.028 [+0.002, +0.070] |       0.742 | +0.020 [-0.009, +0.058] |
| ag_news    |       64 |        0.826 |       0.75  | -0.076 [-0.088, -0.060] |       0.745 | -0.081 [-0.095, -0.067] |
| ag_news    |      256 |        0.873 |       0.75  | -0.122 [-0.127, -0.118] |       0.773 | -0.100 [-0.106, -0.094] |
| vsfc_topic |       16 |        0.288 |       0.663 | +0.375 [+0.309, +0.418] |       0.655 | +0.367 [+0.296, +0.411] |
| vsfc_topic |       64 |        0.486 |       0.663 | +0.177 [+0.122, +0.223] |       0.656 | +0.170 [+0.113, +0.215] |
| vsfc_topic |      256 |        0.701 |       0.663 | -0.038 [-0.055, -0.021] |       0.652 | -0.049 [-0.066, -0.032] |
| vsmec      |       16 |        0.206 |       0.398 | +0.192 [+0.165, +0.219] |       0.393 | +0.186 [+0.161, +0.211] |
| vsmec      |       64 |        0.29  |       0.398 | +0.108 [+0.096, +0.124] |       0.392 | +0.102 [+0.090, +0.117] |
| vsmec      |      256 |        0.403 |       0.398 | -0.005 [-0.024, +0.018] |       0.401 | -0.002 [-0.023, +0.020] |
| vihsd      |       16 |        0.356 |       0.532 | +0.177 [+0.152, +0.207] |       0.536 | +0.181 [+0.158, +0.208] |
| vihsd      |       64 |        0.433 |       0.532 | +0.099 [+0.056, +0.142] |       0.528 | +0.094 [+0.054, +0.135] |
| vihsd      |      256 |        0.501 |       0.532 | +0.032 [+0.021, +0.044] |       0.523 | +0.022 [+0.011, +0.035] |
| banking77  |       16 |        0.031 |       0.596 | +0.564 [+0.558, +0.571] |       0.588 | +0.557 [+0.550, +0.564] |
| banking77  |       64 |        0.125 |       0.596 | +0.471 [+0.447, +0.493] |       0.607 | +0.482 [+0.463, +0.499] |
| banking77  |      256 |        0.332 |       0.596 | +0.264 [+0.242, +0.280] |       0.652 | +0.320 [+0.301, +0.338] |
| dbpedia14  |       16 |        0.629 |       0.887 | +0.257 [+0.217, +0.299] |       0.887 | +0.257 [+0.216, +0.299] |
| dbpedia14  |       64 |        0.949 |       0.887 | -0.063 [-0.067, -0.058] |       0.889 | -0.061 [-0.064, -0.057] |
| dbpedia14  |      256 |        0.979 |       0.887 | -0.092 [-0.095, -0.088] |       0.897 | -0.081 [-0.085, -0.077] |

| dataset    | first budget where the encoder beats written@0   |
|:-----------|:-------------------------------------------------|
| vi_sms     | 16                                               |
| vi_ocd     | 64                                               |
| sst2       | 64                                               |
| ag_news    | 64                                               |
| vsfc_topic | 256                                              |
| vsmec      | 256                                              |
| vihsd      | > 256                                            |
| banking77  | > 256                                            |
| dbpedia14  | 64                                               |

Verdict: **FAIL** (CI > 0 at 16: 7 of 9; at 64: 4 of 9)
