# Analysis of the main grid

![learning curves](figures/learning_curves.png)

## Labels needed to reach 90% of the random start's full-data macro-F1

First budget whose mean macro-F1 over seeds reaches the target; no interpolation. The 90% rule uses only the random start and was fixed after the main grid ran.

| dataset / split        |   target F1 | Random start   | LLM-written start   | Written, signs only   | Written layer frozen   | Written, shuffled words   | TF-IDF + LR   | TF-IDF + NB   |
|:-----------------------|------------:|:---------------|:--------------------|:----------------------|:-----------------------|:--------------------------|:--------------|:--------------|
| vi_sms / official      |       0.824 | 256            | 256                 | 256                   | not reached            | all                       | 256           | 256           |
| vi_ocd / official      |       0.808 | 256            | 128                 | 64                    | not reached            | all                       | 256           | 512           |
| ag_news / official     |       0.796 | all            | all                 | all                   | not reached            | all                       | all           | 512           |
| sst2 / official        |       0.703 | all            | all                 | all                   | not reached            | all                       | all           | all           |
| vi_sms / dedup_grouped |       0.847 | 256            | 256                 | 256                   | not reached            | all                       | 128           | 256           |
| vi_sms / heldout_batch |       0.844 | 128            | all                 | not reached           | not reached            | not reached               | 128           | all           |

## Written start against the best classic baseline (TF-IDF + LR or NB)

| dataset / split        |   labels |   best of LR/NB |   random MLP |   written MLP |   written − best classic |
|:-----------------------|---------:|----------------:|-------------:|--------------:|-------------------------:|
| vi_sms / official      |        8 |           0.692 |        0.561 |         0.648 |                   -0.044 |
| vi_sms / official      |       16 |           0.729 |        0.664 |         0.676 |                   -0.053 |
| vi_sms / official      |       64 |           0.781 |        0.718 |         0.699 |                   -0.082 |
| vi_sms / official      |      256 |           0.859 |        0.853 |         0.828 |                   -0.031 |
| vi_ocd / official      |        8 |           0.614 |        0.615 |         0.779 |                    0.165 |
| vi_ocd / official      |       16 |           0.664 |        0.65  |         0.788 |                    0.124 |
| vi_ocd / official      |       64 |           0.768 |        0.753 |         0.803 |                    0.035 |
| vi_ocd / official      |      256 |           0.83  |        0.817 |         0.824 |                   -0.006 |
| ag_news / official     |        8 |           0.381 |        0.312 |         0.741 |                    0.36  |
| ag_news / official     |       16 |           0.452 |        0.364 |         0.739 |                    0.287 |
| ag_news / official     |       64 |           0.608 |        0.51  |         0.744 |                    0.136 |
| ag_news / official     |      256 |           0.754 |        0.687 |         0.772 |                    0.018 |
| sst2 / official        |        8 |           0.511 |        0.484 |         0.658 |                    0.147 |
| sst2 / official        |       16 |           0.499 |        0.471 |         0.659 |                    0.159 |
| sst2 / official        |       64 |           0.564 |        0.555 |         0.659 |                    0.096 |
| sst2 / official        |      256 |           0.617 |        0.612 |         0.679 |                    0.062 |
| vi_sms / dedup_grouped |        8 |           0.682 |        0.606 |         0.769 |                    0.088 |
| vi_sms / dedup_grouped |       16 |           0.728 |        0.693 |         0.791 |                    0.064 |
| vi_sms / dedup_grouped |       64 |           0.81  |        0.776 |         0.787 |                   -0.024 |
| vi_sms / dedup_grouped |      256 |           0.901 |        0.87  |         0.868 |                   -0.033 |
| vi_sms / heldout_batch |        8 |           0.49  |        0.536 |         0.617 |                    0.127 |
| vi_sms / heldout_batch |       16 |           0.642 |        0.734 |         0.686 |                    0.044 |
| vi_sms / heldout_batch |       64 |           0.768 |        0.765 |         0.78  |                    0.012 |
| vi_sms / heldout_batch |      256 |           0.896 |        0.892 |         0.838 |                   -0.058 |

## Written start by writer LLM (mean macro-F1 over 3 writes x 10 seeds)

|                                      |     0 |    16 |    64 |   256 |
|:-------------------------------------|------:|------:|------:|------:|
| ('ag_news', 'official', 'astra')     | 0.74  | 0.736 | 0.743 | 0.78  |
| ('ag_news', 'official', 'opus')      | 0.76  | 0.742 | 0.746 | 0.763 |
| ('sst2', 'official', 'astra')        | 0.669 | 0.649 | 0.65  | 0.675 |
| ('sst2', 'official', 'opus')         | 0.696 | 0.669 | 0.669 | 0.683 |
| ('vi_ocd', 'official', 'astra')      | 0.821 | 0.813 | 0.821 | 0.835 |
| ('vi_ocd', 'official', 'opus')       | 0.726 | 0.763 | 0.785 | 0.814 |
| ('vi_sms', 'dedup_grouped', 'astra') | 0.74  | 0.804 | 0.807 | 0.868 |
| ('vi_sms', 'dedup_grouped', 'opus')  | 0.649 | 0.779 | 0.767 | 0.869 |
| ('vi_sms', 'heldout_batch', 'astra') | 0.543 | 0.691 | 0.793 | 0.834 |
| ('vi_sms', 'heldout_batch', 'opus')  | 0.46  | 0.681 | 0.766 | 0.842 |
| ('vi_sms', 'official', 'astra')      | 0.626 | 0.691 | 0.718 | 0.826 |
| ('vi_sms', 'official', 'opus')       | 0.54  | 0.662 | 0.68  | 0.83  |
