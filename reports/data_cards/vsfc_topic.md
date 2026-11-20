# Data card: vsfc_topic

- Source: [uitnlp/vietnamese_students_feedback](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) at revision `2d7690615723`
- Language: vi · classes: lecturer, training_program, facility, others · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 11426 unlabelled train texts

## Size, balance, length, coverage

| split   |     n |   empty/whitespace texts |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |   % without diacritics |
|:--------|------:|-------------------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|-----------------------:|
| train   | 11426 |                        0 |         12.71 |              10 |           31 |                76.35 |                        0.11 |                   0.13 |
| test    |  3166 |                        0 |         12.63 |              10 |           32 |                75.82 |                        0.22 |                   0.13 |

| class            |   train |   train % |   test |   test % |
|:-----------------|--------:|----------:|-------:|---------:|
| lecturer         |    8166 |     71.47 |   2290 |    72.33 |
| training_program |    2201 |     19.26 |    572 |    18.07 |
| facility         |     497 |      4.35 |    145 |     4.58 |
| others           |     562 |      4.92 |    159 |     5.02 |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |       1 |         0.01 |
| test rows with an exact duplicate in train                                         |       0 |         0    |
| test rows identical to a train row once numbers, links and masks are collapsed     |       0 |         0    |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |      36 |         1.14 |

Distinct exact-text keys with conflicting labels across the combined train and test rows: 0.
Near matches use MinHash candidates verified by exact Jaccard; candidates can be missed. Cross-split counts are test rows, not pairs. Duplicate rows are retained.
