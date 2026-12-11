# DASS-42 modelling — results

Variant: **full**  |  experiments: **12**  |  rows: 39,775  |  split: train 23,865 / validation 7,955 / test 7,955

All numbers are on the held-out test split. Macro-averaged F1 and macro one-vs-rest ROC-AUC are the primary metrics because every task is imbalanced.

## Best configuration per target / task / regime

| target | task | regime | model | country | weighting | test_accuracy | test_balanced_accuracy | test_precision_macro | test_recall_macro | test_f1_macro | test_f1_weighted | test_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Depression | t5 | r2 | hgb | on | balanced | 0.518 | 0.459 | 0.459 | 0.459 | 0.457 | 0.526 | 0.795 |
| Depression | t2 | r2 | hgb | on | balanced | 0.837 | 0.829 | 0.770 | 0.829 | 0.790 | 0.845 | 0.913 |
| Anxiety | t5 | r2 | hgb | on | balanced | 0.573 | 0.487 | 0.487 | 0.487 | 0.483 | 0.583 | 0.827 |
| Anxiety | t2 | r2 | hgb | on | balanced | 0.857 | 0.855 | 0.804 | 0.855 | 0.823 | 0.862 | 0.935 |
| Stress | t5 | r2 | hgb | on | balanced | 0.550 | 0.534 | 0.528 | 0.534 | 0.528 | 0.556 | 0.843 |
| Stress | t2 | r2 | hgb | on | balanced | 0.856 | 0.851 | 0.824 | 0.851 | 0.835 | 0.859 | 0.934 |

## Reference points (majority-class predictor)

| target | task | predicts | test_accuracy | test_f1_macro | test_f1_weighted |
|---|---|---|---|---|---|
| Depression | t5 | Extremely Severe | 0.341 | 0.102 | 0.174 |
| Depression | t2 | At-least-Mild | 0.777 | 0.437 | 0.680 |
| Anxiety | t5 | Extremely Severe | 0.355 | 0.105 | 0.186 |
| Anxiety | t2 | At-least-Mild | 0.755 | 0.430 | 0.650 |
| Stress | t5 | Normal | 0.297 | 0.092 | 0.136 |
| Stress | t2 | At-least-Mild | 0.703 | 0.413 | 0.581 |

A majority-class predictor already reaches 0.68–0.76 accuracy on the binary task, which is why accuracy alone would be misleading; its macro F1 stays near 0.43.

## HistGradientBoosting − LogisticRegression

Mean change in macro F1 across 6 matched comparisons: **+0.011** (largest gain +0.017).

## Reading the two regimes

* **r1 (demographics only)** is the only regime that could screen someone who has not answered the questionnaire. Its macro F1 stays at 0.24 for 5-class severity — just above the 0.20 random-guess level — and its AUC is ~0.57. Demographics do not support screening.
* **r2 (held-out DASS items + demographics)** predicts one subscale from the other two subscales' items. It is strong (AUC 0.80–0.85 for 5-class, 0.91–0.93 for binary) but it is *questionnaire-based severity estimation*, not independent screening: the respondent must already have answered 28 DASS items, and the three subscales correlate r = 0.67–0.80, so part of the skill is cross-subscale coherence.

## Limitations

* Self-report bands from DASS-42 cutoffs; no clinical interview, no adjudicated diagnosis.
* Convenience internet sample (Open Psychometrics), 145 countries, unlabelled demographic codes, self-selected respondents.
* Country is a coarse proxy; with 145 categories it mostly encodes language/site effects rather than measured context.
* One test set is reused across the grid by design (it is a benchmark, not a model-selection procedure); no configuration was chosen on test.
* The binary target is imbalanced (70–78% at-least-Mild); weighted and unweighted results are reported so the trade-off is visible.
