# Extension: five harder datasets

Rules: `docs/PREREG.md` (extension, P1, P2). Sources: `results/main.csv`, `results/main_ext.csv`. Official splits; written arms averaged over writes, then paired with random on seed.

## Predictions

- **P1a** (gain at 8 labels > 0 on all five new datasets): **confirmed**.
- **P1b** (largest on banking77 and dbpedia14, smallest on vsmec and vihsd): **confirmed**. Observed order, smallest to largest: vihsd, vsmec, vsfc_topic, banking77, dbpedia14.
- **P2** (Spearman ρ of gain at 8 vs number of classes across nine datasets > 0): ρ = +0.91 (p = 0.001, n = 9): **confirmed**.

## Written − random macro-F1 at 8 labels

| dataset    |   classes | new   | gain@8 [95% CI]         |
|:-----------|----------:|:------|:------------------------|
| vi_sms     |         2 | False | +0.086 [+0.035, +0.134] |
| vi_ocd     |         2 | False | +0.164 [+0.128, +0.197] |
| sst2       |         2 | False | +0.174 [+0.148, +0.201] |
| ag_news    |         4 | False | +0.429 [+0.393, +0.465] |
| vsfc_topic |         4 | True  | +0.338 [+0.322, +0.355] |
| vsmec      |         7 | True  | +0.284 [+0.273, +0.295] |
| vihsd      |         3 | True  | +0.216 [+0.206, +0.224] |
| banking77  |        77 | True  | +0.575 [+0.572, +0.579] |
| dbpedia14  |        14 | True  | +0.731 [+0.714, +0.747] |

Per LLM (new datasets):

| dataset    |   astra |   opus |
|:-----------|--------:|-------:|
| vsfc_topic |   0.364 |  0.311 |
| vsmec      |   0.291 |  0.278 |
| vihsd      |   0.208 |  0.223 |
| banking77  |   0.588 |  0.563 |
| dbpedia14  |   0.741 |  0.721 |

## Label savings (new datasets)

Smallest grid budget whose mean macro-F1 reaches 90% of the random start's all-label F1 (same rule as `reports/analysis.md`).

| dataset    |   target (90% of random@all) | random   | written   |
|:-----------|-----------------------------:|:---------|:----------|
| vsfc_topic |                        0.651 | all      | 8         |
| vsmec      |                        0.357 | all      | 8         |
| vihsd      |                        0.547 | all      | all       |
| banking77  |                        0.794 | all      | all       |
| dbpedia14  |                        0.865 | all      | 8         |

![learning curves](figures/learning_curves_ext.png)

Full per-arm tables with paired CIs: `reports/main_ext.md`.
