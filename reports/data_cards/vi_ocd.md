# Data card: vi_ocd

- Source: [tarudesu/ViOCD](https://huggingface.co/datasets/tarudesu/ViOCD) at revision `25e1851683eb`
- Language: vi · classes: non_complaint, complaint · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 4387 unlabelled train texts

## Size, balance, length, coverage

| split   |          n |   % non_complaint |   % complaint |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |   % without diacritics |
|:--------|-----------:|------------------:|--------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|-----------------------:|
| train   |   4.39e+03 |              47.8 |          52.2 |          28.7 |              18 |           76 |                 62.5 |                        0.16 |                   0.71 |
| test    | 549        |              49.2 |          50.8 |          29.1 |              19 |           76 |                 61.5 |                        0    |                   0.18 |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |     154 |         3.51 |
| test rows with an exact duplicate in train                                         |      42 |         7.65 |
| test rows identical to a train row once numbers, links and masks are collapsed     |      42 |         7.65 |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |      44 |         8.01 |

## Train label by domain

| domain   |   complaint |   non_complaint |
|:---------|------------:|----------------:|
| app      |        1206 |             407 |
| cosmetic |         382 |             661 |
| fashion  |         593 |             775 |
| mobile   |         111 |             252 |
