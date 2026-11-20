# Data card: vsmec

- Source: [ura-hcmut/UIT-VSMEC](https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC) at revision `ab642b189eff`
- Language: vi · classes: enjoyment, sadness, anger, fear, disgust, surprise, other · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 5548 unlabelled train texts

## Size, balance, length, coverage

| split   |    n |   empty/whitespace texts |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |   % without diacritics |
|:--------|-----:|-------------------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|-----------------------:|
| train   | 5548 |                        0 |         12.9  |              11 |           30 |                56.55 |                        0.11 |                   0.22 |
| test    |  693 |                        0 |         12.67 |              11 |           28 |                54.68 |                        0.14 |                   0.14 |

| class     |   train |   train % |   test |   test % |
|:----------|--------:|----------:|-------:|---------:|
| enjoyment |    1558 |     28.08 |    193 |    27.85 |
| sadness   |     947 |     17.07 |    116 |    16.74 |
| anger     |     391 |      7.05 |     40 |     5.77 |
| fear      |     318 |      5.73 |     46 |     6.64 |
| disgust   |    1071 |     19.3  |    132 |    19.05 |
| surprise  |     242 |      4.36 |     37 |     5.34 |
| other     |    1021 |     18.4  |    129 |    18.61 |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |       4 |         0.07 |
| test rows with an exact duplicate in train                                         |       0 |         0    |
| test rows identical to a train row once numbers, links and masks are collapsed     |       0 |         0    |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |       1 |         0.14 |

Distinct exact-text keys with conflicting labels across the combined train and test rows: 1.
Near matches use MinHash candidates verified by exact Jaccard; candidates can be missed. Cross-split counts are test rows, not pairs. Duplicate rows are retained.

Licence/access: the mirror lists CC BY-NC-SA 4.0. The [original UIT provider](https://nlp.uit.edu.vn/datasets) asks users to request permission; do not treat the mirror as blanket authorisation.
