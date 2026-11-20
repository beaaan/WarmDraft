# Data card: dbpedia14

- Source: [fancyzhx/dbpedia_14](https://huggingface.co/datasets/fancyzhx/dbpedia_14) at revision `9abd46cf7fc8`
- Language: en · classes: company, educational_institution, artist, athlete, office_holder, mean_of_transportation, building, natural_place, village, animal, plant, album, film, written_work · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 112000 unlabelled train texts

## Size, balance, length, coverage

| split   |      n |   empty/whitespace texts |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |
|:--------|-------:|-------------------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|
| train   | 112000 |                        0 |         50.37 |              50 |           86 |                 49.5 |                        0.01 |
| test    |  14000 |                        0 |         50.31 |              50 |           86 |                 49.5 |                        0    |

| class                   |   train |   train % |   test |   test % |
|:------------------------|--------:|----------:|-------:|---------:|
| company                 |    8000 |      7.14 |   1000 |     7.14 |
| educational_institution |    8000 |      7.14 |   1000 |     7.14 |
| artist                  |    8000 |      7.14 |   1000 |     7.14 |
| athlete                 |    8000 |      7.14 |   1000 |     7.14 |
| office_holder           |    8000 |      7.14 |   1000 |     7.14 |
| mean_of_transportation  |    8000 |      7.14 |   1000 |     7.14 |
| building                |    8000 |      7.14 |   1000 |     7.14 |
| natural_place           |    8000 |      7.14 |   1000 |     7.14 |
| village                 |    8000 |      7.14 |   1000 |     7.14 |
| animal                  |    8000 |      7.14 |   1000 |     7.14 |
| plant                   |    8000 |      7.14 |   1000 |     7.14 |
| album                   |    8000 |      7.14 |   1000 |     7.14 |
| film                    |    8000 |      7.14 |   1000 |     7.14 |
| written_work            |    8000 |      7.14 |   1000 |     7.14 |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |       0 |         0    |
| test rows with an exact duplicate in train                                         |       0 |         0    |
| test rows identical to a train row once numbers, links and masks are collapsed     |       3 |         0.02 |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |      49 |         0.35 |

Distinct exact-text keys with conflicting labels across the combined train and test rows: 0.
Near matches use MinHash candidates verified by exact Jaccard; candidates can be missed. Cross-split counts are test rows, not pairs. Duplicate rows are retained.

The official train and test sets are capped separately with seed 0 (8,000 train and 1,000 test rows per class). Frozen row IDs: `data/splits/dbpedia14/official.json`. Input text is the title followed by a period and the description.
