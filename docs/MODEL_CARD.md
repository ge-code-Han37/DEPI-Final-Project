# Model card — SANO DASS-42 severity estimators

## What these models are

Six families of ordinal classifiers that estimate a DASS-42 severity band for one
subscale (Depression, Anxiety, Stress), either as 5 bands or as a binary
Normal vs at-least-Mild decision.

* Data: Open Psychometrics DASS-42 export, 39,775 respondents × 172 columns.
* Primary sample: **adults 18+**, 32,499 rows (invalid ages > 100 set to missing;
  7,269 respondents aged 13–17 excluded, covered by a separate sensitivity run).
* Label: DASS-42 severity bands (Lovibond & Lovibond, 1995), computed from the 14
  items of that subscale. Scoring verified against the original notebook.
* Splits: one stratified 64/16/20 split per target, persisted as row ids and
  shared by every configuration and both label tasks.

## Intended use

* **Questionnaire-based severity estimation (`r2`).** Given a respondent's
  answers on the other two DASS-42 subscales plus demographics, estimate this
  subscale's band. Uses: research on subscale coherence, a consistency check
  when part of a questionnaire is missing, and as a component inside a larger
  assessment flow that already collects DASS-42.
* **Baseline research (`r1`).** Documenting how far demographics alone can go —
  they cannot screen.

## Out of scope / not for use

* **Not a diagnostic tool.** No clinical interview, no clinician adjudication, no
  validated cutoffs for these *models* (the cutoffs belong to the questionnaire).
* **Not independent screening.** `r2` requires the respondent to have answered 28
  DASS items already. It is not a way to assess someone without a questionnaire.
* Not for triage, treatment selection, medication decisions, insurance,
  employment or educational decisions.
* Not validated for children/adolescents (adult bands), or for clinical
  populations, or for languages other than the questionnaire's validated
  translations.
* Not a substitute for crisis detection — that is handled by explicit rules in
  `sano/safety.py`, not by these models.

## Features and leakage control

`r1`: age, familysize + 12 categorical demographics (+/- `country`).
`r2`: the same plus the 28 items of the two *other* subscales.

Never used, enforced by `ml/config.assert_no_leakage()`:

* the target's own 14 items;
* all `*_Score`, `*_Level`, `*_Raw` columns (any subscale, including the other two
  — they are deterministic functions of `r2`'s item columns and would smuggle a
  near-target signal into `r1`);
* `Age_Group`, `QnI` (presentation order), `QnE` (item latency),
  `introelapse`/`testelapse`/`surveyelapse`;
* `TIPI1–10`, `VCL1–16` (personality / attention checks), `screensize`,
  `uniquenetworklocation`;
* `major` (28.72% missing, 5,308 free-text values — decision D1).

**Residual construct leakage in `r2`, documented not hidden:** DASS subscales
correlate r = 0.67 (D–A), 0.74 (D–S), 0.80 (A–S). A model that predicts
Depression from Anxiety and Stress items partly learns cross-subscale coherence,
which is a property of the instrument, not independent evidence about the person.

## Performance (held-out test, adults, HGB + country, class-weighted)

| Target | Task | Accuracy | Macro F1 | Weighted F1 | Macro OvR AUC |
|---|---|---|---|---|---|
| Depression | 5-class | 0.517 | 0.453 | 0.521 | 0.799 |
| Depression | binary | 0.865 | 0.807 | 0.862 | 0.910 |
| Anxiety | 5-class | 0.553 | 0.464 | 0.563 | 0.810 |
| Anxiety | binary | 0.843 | 0.815 | 0.846 | 0.928 |
| Stress | 5-class | 0.556 | 0.532 | 0.568 | 0.848 |
| Stress | binary | 0.851 | 0.835 | 0.851 | 0.934 |

Reference points: majority-class predictor scores macro F1 ≈ 0.096 (5-class) and
≈ 0.43 (binary) while reaching 0.68–0.76 accuracy on the binary task — accuracy
alone is misleading here.

Demographic-only (`r1`), best configuration per target: macro F1 0.237–0.252 for
5-class (AUC ≈ 0.56–0.57, i.e. ~0.06 above chance) and 0.555–0.600 for binary
(AUC ≈ 0.61–0.64). Conclusion: **demographics alone do not support screening**;
that is the main negative result of this study.

Class weighting: `balanced` raises macro F1 by up to +0.04 while lowering plain
accuracy by 1–3 points (e.g. Depression 5-class HGB: F1 0.453 vs 0.424, accuracy
0.517 vs 0.548). Macro F1 is the reported primary metric for that reason.

Sensitivity (full sample including 13–17): macro F1 within ±0.01 of the adult
values for every target and task — the adult restriction does not change
conclusions.

## Confidence and calibration

`predict_proba` outputs are uncalibrated. Observed maximum-class confidence is
modest (≈ 0.35–0.42 for 5-class, higher for binary). Do not read a probability as
a prevalence estimate. If probabilities are shown to users, calibrate
(`CalibratedClassifierCV`) on the validation split first.

## Ethical and product constraints

* Every surface that shows an estimate must also show the disclaimer
  (`sano/config.py: DISCLAIMER_EN/AR`) and must say "self-report", not
  "diagnosis".
* Do not surface an estimate for a subscale whose items the user answered —
  score it directly (`sano/scoring.py`); the model adds nothing there and would
  make an arithmetic fact look like a prediction.
* Do not use model output to gate access to care, or to reassure a user.
* Aggregate metrics hide subgroup behaviour. `country` has 145 mostly-unlabelled
  values; no fairness audit by gender/age/country has been done beyond the
  country ablation. Treat subgroup performance as unknown.

## Reproduce

```bash
python ml/validate_dataset.py "CLEANED DATASET NOTEBOOK/data (1).csv"   # data audit
python -m ml.train                          # 96 adult experiments
python -m ml.train --sensitivity            # full-sample sensitivity
python -m ml.analyze adults
```

Artifacts: `ml/outputs/models/{experiment_id}.joblib` (full pipeline),
`schema/{experiment_id}.json` (features, category codebook, label mapping,
intended use, limitations), `metrics/`, `reports/`, `confusion_matrices/`,
`splits/`.
