# Co-primary PR-AUC and VI SMS recall@5%FPR (main + main_ext)

Generated from existing `results/main.csv` and `results/main_ext.csv` (10 seeds; written averaged over 6 writes within seed first). Paired difference cells show `mean [95% seed-bootstrap CI]`; `*` marks cells whose paired Student-t 95% CI (`df = 9`) also excludes 0.

## 1. PR-AUC: paired written − random (all 11 panels)

Unlike macro-F1 (where written beats random on all 11 panels at 8 labels), written **loses** on PR-AUC on `vi_sms / official` at every budget (−0.065 at 8 labels) and on `vi_sms / heldout_batch` at 8–16 labels (−0.070, −0.149). The 8-label macro-F1 gain on VI SMS is therefore a decision-threshold/balance effect rather than better score ranking. On the other 9 panels, PR-AUC tracks macro-F1 (+0.028 to +0.672 at 8 labels).

| panel                  | 8                        | 16                       | 64                       | 256                      | all                      |
|:-----------------------|:-------------------------|:-------------------------|:-------------------------|:-------------------------|:-------------------------|
| vi_sms / official      | -0.065 [-0.112, -0.013]* | -0.084 [-0.112, -0.050]* | -0.069 [-0.090, -0.050]* | -0.059 [-0.073, -0.046]* | -0.055 [-0.057, -0.052]* |
| vi_sms / dedup_grouped | +0.028 [-0.009, +0.063]  | +0.028 [-0.004, +0.064]  | +0.018 [+0.007, +0.030]* | +0.004 [+0.000, +0.008]  | -0.005 [-0.007, -0.004]* |
| vi_sms / heldout_batch | -0.070 [-0.183, +0.014]  | -0.149 [-0.278, -0.009]  | +0.018 [-0.046, +0.085]  | +0.012 [-0.028, +0.052]  | -0.043 [-0.048, -0.037]* |
| vi_ocd / official      | +0.158 [+0.126, +0.196]* | +0.133 [+0.107, +0.162]* | +0.036 [+0.030, +0.043]* | -0.000 [-0.004, +0.004]  | -0.013 [-0.014, -0.013]* |
| sst2 / official        | +0.223 [+0.210, +0.236]* | +0.214 [+0.202, +0.226]* | +0.155 [+0.144, +0.164]* | +0.103 [+0.095, +0.112]* | -0.020 [-0.022, -0.018]* |
| ag_news / official     | +0.453 [+0.435, +0.471]* | +0.389 [+0.363, +0.415]* | +0.222 [+0.199, +0.245]* | +0.068 [+0.061, +0.076]* | -0.006 [-0.006, -0.005]* |
| vsfc_topic / official  | +0.303 [+0.277, +0.327]* | +0.305 [+0.278, +0.331]* | +0.260 [+0.244, +0.276]* | +0.153 [+0.143, +0.163]* | -0.005 [-0.007, -0.004]* |
| vsmec / official       | +0.215 [+0.208, +0.222]* | +0.215 [+0.207, +0.223]* | +0.201 [+0.196, +0.207]* | +0.172 [+0.166, +0.179]* | -0.025 [-0.031, -0.019]* |
| vihsd / official       | +0.182 [+0.169, +0.193]* | +0.189 [+0.182, +0.195]* | +0.177 [+0.172, +0.181]* | +0.153 [+0.148, +0.159]* | -0.021 [-0.022, -0.019]* |
| banking77 / official   | +0.613 [+0.611, +0.616]* | +0.594 [+0.590, +0.598]* | +0.488 [+0.480, +0.496]* | +0.314 [+0.308, +0.320]* | -0.014 [-0.014, -0.013]* |
| dbpedia14 / official   | +0.672 [+0.644, +0.699]* | +0.558 [+0.540, +0.575]* | +0.300 [+0.278, +0.320]* | +0.134 [+0.124, +0.146]* | -0.000 [-0.000, -0.000]* |

## 2. VI SMS scam recall at 5% false-positive rate (`recall_at_5fpr`)

### Paired written − random

| panel                  | 8                        | 16                       | 64                       | 256                      | all                      |
|:-----------------------|:-------------------------|:-------------------------|:-------------------------|:-------------------------|:-------------------------|
| vi_sms / official      | -0.064 [-0.117, -0.009]  | -0.101 [-0.156, -0.046]* | -0.058 [-0.093, -0.026]* | -0.012 [-0.061, +0.029]  | -0.066 [-0.074, -0.056]* |
| vi_sms / dedup_grouped | +0.098 [+0.027, +0.170]* | +0.096 [+0.037, +0.158]* | +0.064 [+0.025, +0.097]* | +0.035 [+0.011, +0.055]* | -0.021 [-0.025, -0.017]* |
| vi_sms / heldout_batch | -0.076 [-0.261, +0.047]  | -0.303 [-0.566, +0.001]  | +0.093 [-0.058, +0.280]  | -0.029 [-0.076, +0.005]  | -0.001 [-0.002, +0.001]  |

### Mean recall@5%FPR by arm

| panel                  | arm      |     8 |    16 |    64 |   256 |   all |
|:-----------------------|:---------|------:|------:|------:|------:|------:|
| vi_sms / official      | random   | 0.225 | 0.315 | 0.466 | 0.69  | 0.879 |
| vi_sms / official      | written  | 0.162 | 0.214 | 0.408 | 0.678 | 0.814 |
| vi_sms / official      | shuffled | 0.095 | 0.13  | 0.256 | 0.5   | 0.796 |
| vi_sms / dedup_grouped | random   | 0.342 | 0.432 | 0.577 | 0.772 | 0.942 |
| vi_sms / dedup_grouped | written  | 0.44  | 0.528 | 0.641 | 0.807 | 0.922 |
| vi_sms / dedup_grouped | shuffled | 0.155 | 0.176 | 0.327 | 0.539 | 0.784 |
| vi_sms / heldout_batch | random   | 0.206 | 0.603 | 0.714 | 0.963 | 0.988 |
| vi_sms / heldout_batch | written  | 0.13  | 0.301 | 0.807 | 0.934 | 0.988 |
| vi_sms / heldout_batch | shuffled | 0.374 | 0.354 | 0.427 | 0.503 | 0.819 |

## 3. VI SMS PR-AUC by arm

| panel                  | arm      |     8 |    16 |    64 |   256 |   all |
|:-----------------------|:---------|------:|------:|------:|------:|------:|
| vi_sms / official      | random   | 0.572 | 0.646 | 0.759 | 0.88  | 0.953 |
| vi_sms / official      | written  | 0.507 | 0.563 | 0.69  | 0.822 | 0.899 |
| vi_sms / official      | shuffled | 0.434 | 0.481 | 0.606 | 0.779 | 0.912 |
| vi_sms / dedup_grouped | random   | 0.712 | 0.759 | 0.841 | 0.913 | 0.956 |
| vi_sms / dedup_grouped | written  | 0.741 | 0.787 | 0.859 | 0.917 | 0.951 |
| vi_sms / dedup_grouped | shuffled | 0.549 | 0.581 | 0.7   | 0.82  | 0.916 |
| vi_sms / heldout_batch | random   | 0.435 | 0.611 | 0.695 | 0.795 | 0.905 |
| vi_sms / heldout_batch | written  | 0.365 | 0.462 | 0.713 | 0.806 | 0.862 |
| vi_sms / heldout_batch | shuffled | 0.497 | 0.511 | 0.52  | 0.544 | 0.718 |
