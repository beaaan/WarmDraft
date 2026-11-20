# Data card: ag_news

- Source: [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news) at revision `eb185aade064`
- Language: en · classes: world, sports, business, sci_tech · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 120000 unlabelled train texts

## Size, balance, length, coverage

| split   |       n |   % world |   % sports |   % business |   % sci_tech |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |
|:--------|--------:|----------:|-----------:|-------------:|-------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|
| train   | 1.2e+05 |        25 |         25 |           25 |           25 |          39.5 |              39 |           57 |                 44.7 |                           0 |
| test    | 7.6e+03 |        25 |         25 |           25 |           25 |          39.3 |              39 |           56 |                 44.7 |                           0 |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |     151 |         0.13 |
| test rows with an exact duplicate in train                                         |      10 |         0.13 |
| test rows identical to a train row once numbers, links and masks are collapsed     |      15 |         0.2  |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |     274 |         3.61 |
