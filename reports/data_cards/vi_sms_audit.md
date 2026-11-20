# Vietnamese SMS: deep audit

Source: trannguyenthaituan/vietnamese_sms_dataset @ a90e2bd7e8df (CC BY 4.0, repo created 2026-08-03).

## 1. Train/test leakage in the official split

| check                                                       |   count |   % of test (597) |
|:------------------------------------------------------------|--------:|------------------:|
| test rows verbatim in train                                 |      47 |               7.9 |
| distinct verbatim messages                                  |      27 |               4.5 |
| test rows equal ignoring case and whitespace                |      48 |               8   |
| test rows equal once numbers, links and masks are collapsed |      54 |               9   |
| test rows with a near duplicate in train (Jaccard ≥ 0.85)   |     101 |              16.9 |

The card's 94–96% baselines are 5-fold CV after Jaccard ≥ 0.85 dedup, not scores on this released split.

## 2. Near-duplicate (template) groups

- 2092 groups for 2991 messages; 308 groups have more than one member, covering 1207 messages.
- Largest groups: 75, 67, 37, 29, 24 messages.
- Share of messages in multi-member groups: ham 41.1%, spam/scam 38.2%.

## 3. Label by collection batch (`date`, parsed day-first)

`date` is undocumented and takes only 21 values, so it marks collection batches, not send dates. Most batches are close to a single class.

| date             |   ham |   spam_or_scam |
|:-----------------|------:|---------------:|
| (blank/unparsed) |    14 |              1 |
| 2026-05-28       |     5 |             44 |
| 2026-06-04       |     0 |             14 |
| 2026-06-11       |     0 |              1 |
| 2026-06-18       |    72 |             19 |
| 2026-06-23       |   104 |              1 |
| 2026-06-26       |    57 |              0 |
| 2026-06-29       |    82 |              1 |
| 2026-07-05       |   476 |             61 |
| 2026-07-06       |    59 |              2 |
| 2026-07-10       |   100 |             11 |
| 2026-07-12       |   132 |              9 |
| 2026-07-18       |   179 |             25 |
| 2026-07-21       |     0 |             33 |
| 2026-07-22       |     0 |            253 |
| 2026-07-24       |     1 |            275 |
| 2026-07-25       |    13 |             48 |
| 2026-07-27       |    16 |              0 |
| 2026-07-28       |   219 |              0 |
| 2026-07-29       |     4 |              0 |
| 2026-07-30       |    33 |              0 |
| 2026-08-03       |   627 |              0 |

## 4. Surface cues by label

Carrier and lawful-ad tags are almost always ham, so a model can score well by spotting tags rather than scam content. Error analysis should check predictions on untagged ham.

|                          |   ham |   spam_or_scam |
|:-------------------------|------:|---------------:|
| [TB] tag                 |   432 |              1 |
| [QC] tag                 |   184 |              1 |
| contains a link          |  1138 |            464 |
| no Vietnamese diacritics |  1329 |            239 |
| message_id prefix COM    |  2189 |            760 |
| message_id prefix TE     |     4 |             23 |
| message_id prefix NEW    |     0 |             15 |

## 5. Batch-confound probe (within one class)

TF-IDF + logistic regression predicts the collection batch from text, inside a single class, with 5-fold CV grouped by template and a 200-permutation null. AUC well above the null means batches differ in source or style, so part of what a spam classifier learns on this data may be batch identity rather than scam content.

|                                                |          n |   positives |   cv ROC-AUC |   null mean AUC |   null 95th pct |   p-value |
|:-----------------------------------------------|-----------:|------------:|-------------:|----------------:|----------------:|----------:|
| ham only: 2026-08-03 vs other ham batches      |   2.18e+03 |         627 |        0.928 |           0.499 |            0.53 |     0.005 |
| spam only: 2026-07-22/24 vs other spam batches | 797        |         528 |        0.92  |           0.498 |            0.55 |     0.005 |

## 6. Evaluation splits

| scheme        |   train |   train % spam |   test |   test % spam |
|:--------------|--------:|---------------:|-------:|--------------:|
| official      |    2394 |           26.7 |    597 |          26.5 |
| dedup_grouped |    2079 |           27.3 |    519 |          27.4 |
| heldout_batch |    2006 |           35.3 |    741 |          11.6 |

- `dedup_grouped`: dropped 393 exact duplicates, then 80/20 stratified by label and grouped by template.
- `heldout_batch`: test = batches 2026-07-05, 2026-07-18; dropped 244 train messages sharing a template with the test batches.
- Vocabulary for all three: fitted on the 1038 messages that are in train under every scheme.
