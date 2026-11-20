# Data card: sst2

- Source: [stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2) at revision `8d51e7e4887a`
- Language: en · classes: negative, positive · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 67349 unlabelled train texts

## Size, balance, length, coverage

| split   |          n |   % negative |   % positive |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |
|:--------|-----------:|-------------:|-------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|
| train   |   6.73e+04 |         44.2 |         55.8 |           8.9 |               6 |           24 |                   49 |                        6.78 |
| test    | 872        |         49.1 |         50.9 |          17.8 |              17 |           32 |                   48 |                        0    |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |     371 |         0.55 |
| test rows with an exact duplicate in train                                         |       0 |         0    |
| test rows identical to a train row once numbers, links and masks are collapsed     |       0 |         0    |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |       0 |         0    |

Note: SST-2 train holds phrases from the parse trees, so short sub-phrases of validation sentences can appear in train. Test = the 872-sentence validation split; Hub test labels are hidden.
