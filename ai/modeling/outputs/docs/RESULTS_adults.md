# DASS-42 modelling — results

Variant: **adults**  |  experiments: **96**  |  rows: 32,499  |  split: train 19,499 / validation 6,500 / test 6,500

All numbers are on the held-out test split. Macro-averaged F1 and macro one-vs-rest ROC-AUC are the primary metrics because every task is imbalanced.

## Best configuration per target / task / regime

| target | task | regime | model | country | weighting | test_accuracy | test_balanced_accuracy | test_precision_macro | test_recall_macro | test_f1_macro | test_f1_weighted | test_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Depression | t5 | r1 | hgb | on | balanced | 0.270 | 0.246 | 0.248 | 0.246 | 0.244 | 0.278 | 0.562 |
| Depression | t5 | r2 | hgb | on | balanced | 0.517 | 0.455 | 0.455 | 0.455 | 0.453 | 0.521 | 0.799 |
| Depression | t2 | r1 | hgb | off | balanced | 0.611 | 0.586 | 0.565 | 0.586 | 0.555 | 0.637 | 0.618 |
| Depression | t2 | r2 | hgb | on | unweighted | 0.865 | 0.793 | 0.823 | 0.793 | 0.807 | 0.862 | 0.910 |
| Anxiety | t5 | r1 | hgb | off | balanced | 0.298 | 0.256 | 0.257 | 0.256 | 0.252 | 0.305 | 0.568 |
| Anxiety | t5 | r2 | hgb | off | balanced | 0.554 | 0.464 | 0.467 | 0.464 | 0.464 | 0.563 | 0.812 |
| Anxiety | t2 | r1 | hgb | off | balanced | 0.659 | 0.612 | 0.597 | 0.612 | 0.600 | 0.671 | 0.641 |
| Anxiety | t2 | r2 | hgb | on | unweighted | 0.871 | 0.828 | 0.840 | 0.828 | 0.833 | 0.870 | 0.929 |
| Stress | t5 | r1 | hgb | on | balanced | 0.253 | 0.247 | 0.242 | 0.247 | 0.237 | 0.256 | 0.560 |
| Stress | t5 | r2 | lr | on | balanced | 0.566 | 0.556 | 0.536 | 0.556 | 0.539 | 0.568 | 0.848 |
| Stress | t2 | r1 | hgb | off | balanced | 0.589 | 0.575 | 0.567 | 0.575 | 0.563 | 0.601 | 0.612 |
| Stress | t2 | r2 | hgb | on | unweighted | 0.874 | 0.848 | 0.858 | 0.848 | 0.853 | 0.873 | 0.934 |

## Reference points (majority-class predictor)

| target | task | predicts | test_accuracy | test_f1_macro | test_f1_weighted |
|---|---|---|---|---|---|
| Depression | t5 | Extremely Severe | 0.315 | 0.096 | 0.151 |
| Depression | t2 | At-least-Mild | 0.760 | 0.432 | 0.656 |
| Anxiety | t5 | Extremely Severe | 0.323 | 0.098 | 0.158 |
| Anxiety | t2 | At-least-Mild | 0.732 | 0.423 | 0.618 |
| Stress | t5 | Normal | 0.320 | 0.097 | 0.155 |
| Stress | t2 | At-least-Mild | 0.680 | 0.405 | 0.550 |

A majority-class predictor already reaches 0.68–0.76 accuracy on the binary task, which is why accuracy alone would be misleading; its macro F1 stays near 0.43.

## Adding Country

Mean change in macro F1 across 48 matched comparisons: **+0.001** (largest gain +0.009).

## Class weighting (balanced − unweighted)

Mean change in macro F1 across 48 matched comparisons: **+0.036** (largest gain +0.098).

## HistGradientBoosting − LogisticRegression

Mean change in macro F1 across 48 matched comparisons: **+0.012** (largest gain +0.057).

## Reading the two regimes

* **r1 (demographics only)** is the only regime that could screen someone who has not answered the questionnaire. Its macro F1 stays at 0.24 for 5-class severity — just above the 0.20 random-guess level — and its AUC is ~0.57. Demographics do not support screening.
* **r2 (held-out DASS items + demographics)** predicts one subscale from the other two subscales' items. It is strong (AUC 0.80–0.85 for 5-class, 0.91–0.93 for binary) but it is *questionnaire-based severity estimation*, not independent screening: the respondent must already have answered 28 DASS items, and the three subscales correlate r = 0.67–0.80, so part of the skill is cross-subscale coherence.

## Limitations

* Self-report bands from DASS-42 cutoffs; no clinical interview, no adjudicated diagnosis.
* Convenience internet sample (Open Psychometrics), 145 countries, unlabelled demographic codes, self-selected respondents.
* Country is a coarse proxy; with 145 categories it mostly encodes language/site effects rather than measured context.
* One test set is reused across the grid by design (it is a benchmark, not a model-selection procedure); no configuration was chosen on test.
* The binary target is imbalanced (70–78% at-least-Mild); weighted and unweighted results are reported so the trade-off is visible.
