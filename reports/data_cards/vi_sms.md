# Data card: vi_sms

- Source: [trannguyenthaituan/vietnamese_sms_dataset](https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset) at revision `a90e2bd7e8df`
- Language: vi · classes: ham, spam_or_scam · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 1038 unlabelled train texts

## Size, balance, length, coverage

| split   |          n |   % ham |   % spam_or_scam |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |   % without diacritics |
|:--------|-----------:|--------:|-----------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|-----------------------:|
| train   |   2.39e+03 |    73.3 |             26.7 |          42.6 |              38 |           82 |                 70.3 |                        0.04 |                   49.1 |
| test    | 597        |    73.5 |             26.5 |          36   |              32 |           70 |                 62.8 |                        0    |                   65.8 |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |     333 |        13.9  |
| test rows with an exact duplicate in train                                         |      48 |         8.04 |
| test rows identical to a train row once numbers, links and masks are collapsed     |      54 |         9.05 |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |     101 |        16.9  |
