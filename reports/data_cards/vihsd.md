# Data card: vihsd

- Source: [ura-hcmut/UIT-ViHSD](https://huggingface.co/datasets/ura-hcmut/UIT-ViHSD) at revision `16c4f67cf509`
- Language: vi · classes: clean, offensive, hate · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 24048 unlabelled train texts

## Size, balance, length, coverage

| split   |     n |   empty/whitespace texts |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |   % without diacritics |
|:--------|------:|-------------------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|-----------------------:|
| train   | 24048 |                        2 |         11.22 |               8 |           31 |                51.39 |                        2.59 |                   7.58 |
| test    |  6680 |                        0 |         11.21 |               8 |           32 |                50.99 |                        2.75 |                   8.47 |

| class     |   train |   train % |   test |   test % |
|:----------|--------:|----------:|-------:|---------:|
| clean     |   19886 |     82.69 |   5548 |    83.05 |
| offensive |    1606 |      6.68 |    444 |     6.65 |
| hate      |    2556 |     10.63 |    688 |    10.3  |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |    1518 |         6.31 |
| test rows with an exact duplicate in train                                         |     802 |        12    |
| test rows identical to a train row once numbers, links and masks are collapsed     |     824 |        12.3  |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |     878 |        13.1  |

Distinct exact-text keys with conflicting labels across the combined train and test rows: 205.
Near matches use MinHash candidates verified by exact Jaccard; candidates can be missed. Cross-split counts are test rows, not pairs. Duplicate rows are retained.

Licence/access: the mirror lists CC BY-NC-SA 4.0. The [original UIT provider](https://nlp.uit.edu.vn/datasets) asks users to request permission; do not treat the mirror as blanket authorisation.
