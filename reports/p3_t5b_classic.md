# Baselines: test macro-F1 (mean ± std over seeds 20-39)

Frozen hyperparameters from `configs/frozen.json` (tuned on en_sms only). LR/NB at `all` run once (deterministic).

## banking77 / official

| model    | 256           |
|:---------|:--------------|
| tfidf_lr | 0.421 ± 0.015 |
| tfidf_nb | 0.395 ± 0.010 |

## dbpedia14 / official

| model    | 256           |
|:---------|:--------------|
| tfidf_lr | 0.833 ± 0.093 |
| tfidf_nb | 0.839 ± 0.007 |

## vihsd / official

| model    | 256           |
|:---------|:--------------|
| tfidf_lr | 0.319 ± 0.012 |
| tfidf_nb | 0.381 ± 0.017 |

## vsfc_topic / official

| model    | 256           |
|:---------|:--------------|
| tfidf_lr | 0.526 ± 0.036 |
| tfidf_nb | 0.554 ± 0.014 |

## vsmec / official

| model    | 256           |
|:---------|:--------------|
| tfidf_lr | 0.243 ± 0.025 |
| tfidf_nb | 0.280 ± 0.021 |
