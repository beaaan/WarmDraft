# Training dynamics: written start vs random start

Rules: `docs/PREREG.md` (extension, D1–D4, P3). Source: `results/{dynamics,dynamics_ext}.csv`. The frozen schedule is short (max(30 steps, 5 epochs)), so step counts are small; test-set trajectories are descriptive only.

## Prediction P3

| panel                  | faster at 16/64/256   | steadier at 16/64/256 (CI < 1)   | P3            |
|:-----------------------|:----------------------|:---------------------------------|:--------------|
| sst2 / official        | True                  | False                            | not confirmed |
| ag_news / official     | True                  | True                             | confirmed     |
| vi_sms / official      | False                 | False                            | not confirmed |
| vi_sms / dedup_grouped | False                 | False                            | not confirmed |
| vi_sms / heldout_batch | False                 | False                            | not confirmed |
| vi_ocd / official      | True                  | False                            | not confirmed |
| dbpedia14 / official   | True                  | True                             | confirmed     |
| vsfc_topic / official  | True                  | True                             | confirmed     |
| vsmec / official       | True                  | True                             | confirmed     |
| vihsd / official       | True                  | False                            | not confirmed |
| banking77 / official   | True                  | False                            | not confirmed |

## D1 steps to match and D3 stability

| panel                  | budget   |   steps (total) | D1 median steps to match, random   | D1 median steps to match, written   |   D1 reached, written % |   D3 SD random |   D3 SD written (write-avg) | D3 per-write SD ratio w/r   |
|:-----------------------|:---------|----------------:|:-----------------------------------|:------------------------------------|------------------------:|---------------:|----------------------------:|:----------------------------|
| sst2 / official        | all      |            1320 | 100                                | 100                                 |                100      |         0.0066 |                      0.0039 | 1.23 [0.92, 1.68]           |
| ag_news / official     | all      |            2345 | 600                                | 900                                 |                100      |         0.0014 |                      0.0015 | 1.29 [1.02, 2.49]           |
| sst2 / official        | 16       |              30 | 20                                 | 0                                   |                100      |         0.0618 |                      0.0207 | 0.39 [0.31, 0.54]           |
| sst2 / official        | 64       |              30 | 25                                 | 0                                   |                100      |         0.0216 |                      0.0084 | 0.66 [0.51, 0.93]           |
| sst2 / official        | 256      |              30 | 20                                 | 0                                   |                100      |         0.0187 |                      0.0108 | 0.69 [0.44, 1.07]           |
| ag_news / official     | 16       |              30 | 25                                 | 0                                   |                100      |         0.0713 |                      0.0072 | 0.13 [0.10, 0.26]           |
| ag_news / official     | 64       |              30 | 20                                 | 0                                   |                100      |         0.0654 |                      0.01   | 0.19 [0.13, 0.32]           |
| ag_news / official     | 256      |              30 | 20                                 | 0                                   |                100      |         0.0399 |                      0.0048 | 0.16 [0.10, 0.47]           |
| vi_sms / official      | all      |              50 | 50                                 | never                               |                  0      |         0.0032 |                      0.003  | 1.86 [1.35, 2.93]           |
| vi_sms / dedup_grouped | all      |              45 | 38                                 | never                               |                 40      |         0.0034 |                      0.0029 | 1.53 [0.91, 2.77]           |
| vi_sms / heldout_batch | all      |              40 | 35                                 | never                               |                 16.6667 |         0.0208 |                      0.0041 | 0.32 [0.26, 0.43]           |
| vi_ocd / official      | all      |              90 | 50                                 | 90                                  |                 61.6667 |         0.0025 |                      0.0028 | 1.73 [1.12, 3.39]           |
| vi_sms / official      | 16       |              30 | 15                                 | 5                                   |                 73.3333 |         0.0915 |                      0.0413 | 0.53 [0.39, 0.73]           |
| vi_sms / official      | 64       |              30 | 20                                 | 20                                  |                 56.6667 |         0.067  |                      0.0663 | 1.04 [0.63, 1.77]           |
| vi_sms / official      | 256      |              30 | 30                                 | never                               |                 38.3333 |         0.0157 |                      0.0221 | 1.72 [1.00, 3.55]           |
| vi_sms / dedup_grouped | 16       |              30 | 30                                 | 2                                   |                100      |         0.0839 |                      0.0219 | 0.38 [0.30, 0.93]           |
| vi_sms / dedup_grouped | 64       |              30 | never                              | 5                                   |                 85      |         0.0368 |                      0.0334 | 1.04 [0.71, 1.47]           |
| vi_sms / dedup_grouped | 256      |              30 | 30                                 | 30                                  |                 60      |         0.0172 |                      0.0183 | 1.27 [0.81, 2.15]           |
| vi_sms / heldout_batch | 16       |              30 | 30                                 | never                               |                 48.3333 |         0.1339 |                      0.0603 | 0.68 [0.47, 1.78]           |
| vi_sms / heldout_batch | 64       |              30 | 25                                 | 5                                   |                 88.3333 |         0.1452 |                      0.055  | 0.55 [0.36, 1.48]           |
| vi_sms / heldout_batch | 256      |              30 | never                              | never                               |                 18.3333 |         0.0383 |                      0.0183 | 0.82 [0.48, 1.46]           |
| vi_ocd / official      | 16       |              30 | 15                                 | 0                                   |                100      |         0.0535 |                      0.0077 | 0.23 [0.14, 0.45]           |
| vi_ocd / official      | 64       |              30 | 20                                 | 0                                   |                100      |         0.0207 |                      0.0106 | 0.77 [0.50, 1.37]           |
| vi_ocd / official      | 256      |              30 | 20                                 | 8                                   |                 83.3333 |         0.0125 |                      0.0084 | 0.93 [0.62, 2.02]           |
| dbpedia14 / official   | all      |            2190 | 200                                | 600                                 |                100      |         0.0008 |                      0.0004 | 0.77 [0.51, 1.34]           |
| dbpedia14 / official   | 16       |              30 | never                              | 0                                   |                100      |         0.046  |                      0.0016 | 0.06 [0.04, 0.09]           |
| dbpedia14 / official   | 64       |              30 | 30                                 | 0                                   |                100      |         0.0432 |                      0.002  | 0.07 [0.05, 0.10]           |
| dbpedia14 / official   | 256      |              30 | 30                                 | 0                                   |                100      |         0.0357 |                      0.0022 | 0.08 [0.05, 0.15]           |
| vsfc_topic / official  | all      |             225 | 200                                | 200                                 |                 83.3333 |         0.007  |                      0.0009 | 0.53 [0.38, 0.84]           |
| vsmec / official       | all      |             110 | 110                                | 0                                   |                100      |         0.0146 |                      0.0031 | 0.43 [0.30, 0.83]           |
| vihsd / official       | all      |             470 | 470                                | never                               |                  0      |         0.0069 |                      0.0037 | 0.71 [0.53, 1.33]           |
| banking77 / official   | all      |             200 | 200                                | 200                                 |                 53.3333 |         0.0033 |                      0.0013 | 0.57 [0.41, 0.84]           |
| vsfc_topic / official  | 16       |              30 | 5                                  | 0                                   |                100      |         0.0234 |                      0.0074 | 0.45 [0.26, 0.79]           |
| vsfc_topic / official  | 64       |              30 | 15                                 | 0                                   |                100      |         0.0359 |                      0.0099 | 0.34 [0.18, 0.62]           |
| vsfc_topic / official  | 256      |              30 | 30                                 | 0                                   |                100      |         0.0573 |                      0.0076 | 0.18 [0.13, 0.30]           |
| vsmec / official       | 16       |              30 | 30                                 | 0                                   |                100      |         0.0195 |                      0.0049 | 0.50 [0.36, 0.74]           |
| vsmec / official       | 64       |              30 | 30                                 | 0                                   |                100      |         0.021  |                      0.0029 | 0.48 [0.32, 0.79]           |
| vsmec / official       | 256      |              30 | 30                                 | 0                                   |                100      |         0.0206 |                      0.0053 | 0.44 [0.29, 0.87]           |
| vihsd / official       | 16       |              30 | 20                                 | 0                                   |                100      |         0.0148 |                      0.0042 | 0.35 [0.21, 1.41]           |
| vihsd / official       | 64       |              30 | 10                                 | 0                                   |                100      |         0.0082 |                      0.0042 | 0.67 [0.46, 1.30]           |
| vihsd / official       | 256      |              30 | 15                                 | 0                                   |                100      |         0.0109 |                      0.0101 | 1.03 [0.65, 1.57]           |
| banking77 / official   | 16       |              30 | 10                                 | 0                                   |                100      |         0.0043 |                      0.0071 | 2.03 [1.28, 3.29]           |
| banking77 / official   | 64       |              30 | 30                                 | 0                                   |                100      |         0.0146 |                      0.0069 | 0.59 [0.40, 1.05]           |
| banking77 / official   | 256      |              30 | 30                                 | 0                                   |                100      |         0.0097 |                      0.0055 | 0.75 [0.44, 2.06]           |

## D2 any-time macro-F1

| panel                  | budget   |   D2 F1@10 random |   D2 F1@10 written |   D2 F1@30 random |   D2 F1@30 written |   D2 F1@100 random |   D2 F1@100 written |
|:-----------------------|:---------|------------------:|-------------------:|------------------:|-------------------:|-------------------:|--------------------:|
| sst2 / official        | all      |             0.556 |              0.716 |             0.727 |              0.753 |              0.781 |               0.778 |
| ag_news / official     | all      |             0.649 |              0.776 |             0.811 |              0.813 |              0.86  |               0.848 |
| sst2 / official        | 16       |             0.41  |              0.677 |             0.471 |              0.659 |              0.471 |               0.659 |
| sst2 / official        | 64       |             0.485 |              0.679 |             0.555 |              0.659 |              0.555 |               0.659 |
| sst2 / official        | 256      |             0.561 |              0.693 |             0.612 |              0.679 |              0.612 |               0.679 |
| ag_news / official     | 16       |             0.272 |              0.75  |             0.364 |              0.739 |              0.364 |               0.739 |
| ag_news / official     | 64       |             0.407 |              0.757 |             0.51  |              0.744 |              0.51  |               0.744 |
| ag_news / official     | 256      |             0.589 |              0.769 |             0.687 |              0.772 |              0.687 |               0.772 |
| vi_sms / official      | all      |             0.81  |              0.774 |             0.893 |              0.86  |              0.916 |               0.884 |
| vi_sms / dedup_grouped | all      |             0.741 |              0.841 |             0.923 |              0.907 |              0.941 |               0.929 |
| vi_sms / heldout_batch | all      |             0.663 |              0.804 |             0.927 |              0.844 |              0.938 |               0.88  |
| vi_ocd / official      | all      |             0.786 |              0.819 |             0.884 |              0.849 |              0.898 |               0.891 |
| vi_sms / official      | 16       |             0.596 |              0.666 |             0.664 |              0.676 |              0.664 |               0.676 |
| vi_sms / official      | 64       |             0.612 |              0.691 |             0.718 |              0.699 |              0.718 |               0.699 |
| vi_sms / official      | 256      |             0.767 |              0.753 |             0.853 |              0.828 |              0.853 |               0.828 |
| vi_sms / dedup_grouped | 16       |             0.601 |              0.784 |             0.693 |              0.791 |              0.693 |               0.791 |
| vi_sms / dedup_grouped | 64       |             0.594 |              0.796 |             0.776 |              0.787 |              0.776 |               0.787 |
| vi_sms / dedup_grouped | 256      |             0.73  |              0.825 |             0.87  |              0.868 |              0.87  |               0.868 |
| vi_sms / heldout_batch | 16       |             0.625 |              0.651 |             0.734 |              0.686 |              0.734 |               0.686 |
| vi_sms / heldout_batch | 64       |             0.644 |              0.756 |             0.765 |              0.78  |              0.765 |               0.78  |
| vi_sms / heldout_batch | 256      |             0.701 |              0.8   |             0.892 |              0.838 |              0.892 |               0.838 |
| vi_ocd / official      | 16       |             0.581 |              0.792 |             0.65  |              0.788 |              0.65  |               0.788 |
| vi_ocd / official      | 64       |             0.686 |              0.803 |             0.753 |              0.803 |              0.753 |               0.803 |
| vi_ocd / official      | 256      |             0.766 |              0.812 |             0.817 |              0.824 |              0.817 |               0.824 |
| dbpedia14 / official   | all      |             0.488 |              0.897 |             0.833 |              0.907 |              0.938 |               0.927 |
| dbpedia14 / official   | 16       |             0.09  |              0.888 |             0.2   |              0.887 |              0.2   |               0.887 |
| dbpedia14 / official   | 64       |             0.279 |              0.891 |             0.502 |              0.889 |              0.502 |               0.889 |
| dbpedia14 / official   | 256      |             0.441 |              0.895 |             0.727 |              0.898 |              0.727 |               0.898 |
| vsfc_topic / official  | all      |             0.272 |              0.675 |             0.399 |              0.683 |              0.661 |               0.704 |
| vsmec / official       | all      |             0.114 |              0.404 |             0.147 |              0.413 |              0.383 |               0.434 |
| vihsd / official       | all      |             0.303 |              0.539 |             0.304 |              0.544 |              0.453 |               0.557 |
| banking77 / official   | all      |             0.214 |              0.638 |             0.516 |              0.693 |              0.838 |               0.816 |
| vsfc_topic / official  | 16       |             0.258 |              0.663 |             0.264 |              0.656 |              0.264 |               0.656 |
| vsfc_topic / official  | 64       |             0.255 |              0.663 |             0.291 |              0.651 |              0.291 |               0.651 |
| vsfc_topic / official  | 256      |             0.294 |              0.665 |             0.378 |              0.654 |              0.378 |               0.654 |
| vsmec / official       | 16       |             0.076 |              0.398 |             0.118 |              0.393 |              0.118 |               0.393 |
| vsmec / official       | 64       |             0.098 |              0.396 |             0.13  |              0.392 |              0.13  |               0.392 |
| vsmec / official       | 256      |             0.12  |              0.4   |             0.159 |              0.4   |              0.159 |               0.4   |
| vihsd / official       | 16       |             0.231 |              0.537 |             0.312 |              0.534 |              0.312 |               0.534 |
| vihsd / official       | 64       |             0.285 |              0.537 |             0.311 |              0.527 |              0.311 |               0.527 |
| vihsd / official       | 256      |             0.302 |              0.538 |             0.318 |              0.52  |              0.318 |               0.52  |
| banking77 / official   | 16       |             0.029 |              0.597 |             0.034 |              0.585 |              0.034 |               0.585 |
| banking77 / official   | 64       |             0.113 |              0.608 |             0.169 |              0.609 |              0.169 |               0.609 |
| banking77 / official   | 256      |             0.176 |              0.63  |             0.359 |              0.653 |              0.359 |               0.653 |

## D4 loss jitter (mean |Δ loss|, second half of training)

| panel                  | budget   |   D4 jitter random |   D4 jitter written |
|:-----------------------|:---------|-------------------:|--------------------:|
| sst2 / official        | all      |             0.0359 |              0.0325 |
| ag_news / official     | all      |             0.0481 |              0.0507 |
| sst2 / official        | 16       |             0.0142 |              0.0054 |
| sst2 / official        | 64       |             0.0142 |              0.0056 |
| sst2 / official        | 256      |             0.0133 |              0.0056 |
| ag_news / official     | 16       |             0.0326 |              0.0104 |
| ag_news / official     | 64       |             0.0322 |              0.009  |
| ag_news / official     | 256      |             0.0329 |              0.0102 |
| vi_sms / official      | all      |             0.0169 |              0.0222 |
| vi_sms / dedup_grouped | all      |             0.0168 |              0.026  |
| vi_sms / heldout_batch | all      |             0.0187 |              0.0291 |
| vi_ocd / official      | all      |             0.027  |              0.031  |
| vi_sms / official      | 16       |             0.005  |              0.0014 |
| vi_sms / official      | 64       |             0.0055 |              0.0014 |
| vi_sms / official      | 256      |             0.007  |              0.0023 |
| vi_sms / dedup_grouped | 16       |             0.0058 |              0.0017 |
| vi_sms / dedup_grouped | 64       |             0.0062 |              0.0021 |
| vi_sms / dedup_grouped | 256      |             0.0076 |              0.0025 |
| vi_sms / heldout_batch | 16       |             0.0063 |              0.0018 |
| vi_sms / heldout_batch | 64       |             0.0066 |              0.0029 |
| vi_sms / heldout_batch | 256      |             0.0079 |              0.0034 |
| vi_ocd / official      | 16       |             0.0115 |              0.003  |
| vi_ocd / official      | 64       |             0.0115 |              0.0027 |
| vi_ocd / official      | 256      |             0.0127 |              0.0043 |
| dbpedia14 / official   | all      |             0.0303 |              0.0323 |
| dbpedia14 / official   | 16       |             0.0596 |              0.0042 |
| dbpedia14 / official   | 64       |             0.0617 |              0.0071 |
| dbpedia14 / official   | 256      |             0.0628 |              0.0086 |
| vsfc_topic / official  | all      |             0.0468 |              0.0534 |
| vsmec / official       | all      |             0.0445 |              0.0886 |
| vihsd / official       | all      |             0.0461 |              0.0494 |
| banking77 / official   | all      |             0.0455 |              0.0596 |
| vsfc_topic / official  | 16       |             0.0295 |              0.0068 |
| vsfc_topic / official  | 64       |             0.0275 |              0.0084 |
| vsfc_topic / official  | 256      |             0.027  |              0.0083 |
| vsmec / official       | 16       |             0.0427 |              0.0215 |
| vsmec / official       | 64       |             0.0405 |              0.024  |
| vsmec / official       | 256      |             0.0362 |              0.0273 |
| vihsd / official       | 16       |             0.0231 |              0.0073 |
| vihsd / official       | 64       |             0.0224 |              0.0072 |
| vihsd / official       | 256      |             0.0219 |              0.0089 |
| banking77 / official   | 16       |             0.1137 |              0.0272 |
| banking77 / official   | 64       |             0.1316 |              0.0253 |
| banking77 / official   | 256      |             0.1267 |              0.0272 |

![dynamics 64](figures/dynamics_64.png)

![dynamics all](figures/dynamics_all.png)
