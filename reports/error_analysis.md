# Error analysis (descriptive, not pre-registered)

Seeds 0–5, seed s uses write s, as in T10/T11. W = written model, E = fine-tuned encoder, D = BERT distilled from W@0.

## A. Written model vs encoder: where they disagree

Share of test texts where W and E predict the same class, and who is right when they do not. Mean over seeds.

| dataset    |   labels | agree   |   acc. when agree | W right when disagree   | E right   | both wrong   |
|:-----------|---------:|:--------|------------------:|:------------------------|:----------|:-------------|
| vi_sms     |       16 | 78%     |              0.86 | 44%                     | 56%       | 0%           |
| vi_sms     |       64 | 82%     |              0.9  | 43%                     | 57%       | 0%           |
| vi_ocd     |       16 | 75%     |              0.87 | 52%                     | 48%       | 0%           |
| vi_ocd     |       64 | 82%     |              0.91 | 34%                     | 66%       | 0%           |
| sst2       |       16 | 63%     |              0.73 | 58%                     | 42%       | 0%           |
| sst2       |       64 | 69%     |              0.8  | 35%                     | 65%       | 0%           |
| ag_news    |       16 | 66%     |              0.89 | 44%                     | 43%       | 13%          |
| ag_news    |       64 | 75%     |              0.9  | 28%                     | 59%       | 13%          |
| vsfc_topic |       16 | 77%     |              0.87 | 67%                     | 24%       | 9%           |
| vsfc_topic |       64 | 81%     |              0.88 | 57%                     | 33%       | 10%          |
| vsmec      |       16 | 28%     |              0.6  | 35%                     | 24%       | 41%          |
| vsmec      |       64 | 35%     |              0.63 | 32%                     | 31%       | 37%          |
| vihsd      |       16 | 85%     |              0.9  | 41%                     | 38%       | 20%          |
| vihsd      |       64 | 84%     |              0.9  | 47%                     | 36%       | 18%          |
| banking77  |       16 | 11%     |              0.6  | 58%                     | 2%        | 40%          |
| banking77  |       64 | 14%     |              0.77 | 58%                     | 4%        | 38%          |
| dbpedia14  |       16 | 63%     |              0.97 | 75%                     | 15%       | 10%          |
| dbpedia14  |       64 | 88%     |              0.98 | 22%                     | 69%       | 9%           |

## B. Vocabulary coverage at zero labels

A text is covered if it contains at least one term the write gave a weight. Accuracy of W@0 and D@0 on covered and uncovered test texts. Mean over seeds.

| dataset    | texts with no written term   | W@0 acc. (covered / not)   | D@0 acc. (covered / not)   |
|:-----------|:-----------------------------|:---------------------------|:---------------------------|
| vi_sms     | 4%                           | 0.64 / 0.64                | 0.74 / 0.52                |
| vi_ocd     | 5%                           | 0.78 / 0.63                | 0.81 / 0.72                |
| sst2       | 14%                          | 0.72 / 0.50                | 0.82 / 0.78                |
| ag_news    | 5%                           | 0.78 / 0.24                | 0.87 / 0.76                |
| vsfc_topic | 4%                           | 0.84 / 0.42                | 0.86 / 0.45                |
| vsmec      | 19%                          | 0.45 / 0.33                | 0.49 / 0.38                |
| vihsd      | 42%                          | 0.72 / 0.92                | 0.76 / 0.91                |
| banking77  | 0%                           | 0.60 / 0.02                | 0.24 / 0.08                |
| dbpedia14  | 1%                           | 0.90 / 0.12                | 0.97 / 0.86                |

## C. Wrong-sign written terms (binary sets)

Terms the write pushes toward one class (output weights × first-layer weights, ReLU ignored) while the training labels associate them with the other (|log-odds| > 0.5, at least 20 training texts). Sorted by how many of the 6 writes get the sign wrong (at least 3), then by frequency.

### vi_sms

| term        |   writes with wrong sign (of 6) | wrong writes push toward   | labels say   | train count (ham / spam_or_scam)   |
|:------------|--------------------------------:|:---------------------------|:-------------|:-----------------------------------|
| truy cap    |                               6 | spam_or_scam               | ham          | 299 / 7                            |
| tai khoan   |                               6 | spam_or_scam               | ham          | 259 / 32                           |
| truy cập    |                               6 | spam_or_scam               | ham          | 269 / 7                            |
| lh <number> |                               6 | spam_or_scam               | ham          | 246 / 4                            |
| xac         |                               6 | spam_or_scam               | ham          | 98 / 16                            |
| tham gia    |                               6 | spam_or_scam               | ham          | 91 / 15                            |
| lh          |                               5 | spam_or_scam               | ham          | 653 / 7                            |
| tại <url>   |                               5 | spam_or_scam               | ham          | 337 / 48                           |

`<url>`: 957 ham and 420 spam training messages contain a link; 6 of 6 writes push it toward spam (median push +4.35).

### vi_ocd

| term     |   writes with wrong sign (of 6) | wrong writes push toward   | labels say   | train count (non_complaint / complaint)   |
|:---------|--------------------------------:|:---------------------------|:-------------|:------------------------------------------|
| đầy đủ   |                               6 | non_complaint              | complaint    | 82 / 445                                  |
| hay      |                               6 | non_complaint              | complaint    | 155 / 316                                 |
| bài đánh |                               3 | non_complaint              | complaint    | 66 / 439                                  |
| giá đầy  |                               3 | non_complaint              | complaint    | 66 / 439                                  |
| chơi     |                               3 | non_complaint              | complaint    | 120 / 317                                 |
| tặng     |                               3 | non_complaint              | complaint    | 40 / 125                                  |

### sst2

No wrong-sign terms.
