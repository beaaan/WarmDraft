# Data card: en_sms

- Source: [ucirvine/sms_spam](https://huggingface.co/datasets/ucirvine/sms_spam) at revision `cae486f927c2`
- Language: en · classes: ham, spam · role: tune
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 4459 unlabelled train texts

## Size, balance, length, coverage

| split                 |        n |   % ham |   % spam |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |
|:----------------------|---------:|--------:|---------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|
| train                 | 4.46e+03 |    86.6 |     13.4 |          16.4 |              13 |         34.1 |                 56.7 |                        0.2  |
| test (dev for en_sms) | 1.12e+03 |    86.5 |     13.4 |          16.5 |              13 |         35   |                 54.1 |                        0.54 |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |     329 |         7.38 |
| test rows with an exact duplicate in train                                         |       0 |         0    |
| test rows identical to a train row once numbers, links and masks are collapsed     |       0 |         0    |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |       0 |         0    |
