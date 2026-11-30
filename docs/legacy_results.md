# Legacy experiment audit (pre-cleanup)

This file preserves the state of the project before the v2 dataset and pipeline.
The original folders (`down/`, `down2/` … `down5/`) were moved to the local-only
`archive/` directory and removed from git tracking. Git tag `legacy-experiments`
contains the same state.

## Dataset used by the legacy experiments

- 250 adilet sentence rows.
- Labels were AI-drafted, not independently human-annotated. The `down2` README
  says this explicitly; `down/script.py` applies a hard-coded label dictionary.
- 4 rows had blank labels.
- Label counts: OBLIGATION=110, PERMISSION=33, OTHER=93, PROHIBITION=10, blank=4.
- Document-level split: 155 train / 43 validation / 51 test.

## Legacy label distribution

| Split | OBLIGATION | PROHIBITION | PERMISSION | OTHER |
|---|---:|---:|---:|---:|
| Train | 66 | 5 | 20 | 64 |
| Validation | 11 | 0 | 7 | 25 |
| Test | 10 | 3 | 6 | 32 |

The test set is 63% OTHER. Validation contains no PROHIBITION example and the
training set contains only five.

## Legacy test results (51 rows)

| Approach | Accuracy | Macro-F1 (present) | Weighted-F1 | Predicted labels |
|---|---:|---:|---:|---|
| Majority baseline (always OTHER) | 0.627 | — | — | OTHER ×51 |
| Rule-based | 0.725 | 0.511 | 0.669 | OTHER ×45, OBLIGATION ×4, PERMISSION ×1, PROHIBITION ×1 |
| TF-IDF + LogisticRegression | 0.392 | 0.266 | 0.402 | mixed |
| ruBERT-tiny2 | 0.098 | 0.052 | 0.062 | OBLIGATION ×40, OTHER ×9, PERMISSION ×2 |
| Zero-shot MiniLM (XNLI) | 0.118 | 0.174 | 0.052 | PERMISSION ×45, OBLIGATION ×4, PROHIBITION ×1, OTHER ×1 |

Per-class rule results: OBLIGATION P=0.75 / R=0.30 / F1=0.43; PROHIBITION
P=1.00 / R=0.33 / F1=0.50; PERMISSION P=1.00 / R=0.17 / F1=0.29; OTHER
P=0.71 / R=1.00 / F1=0.83.

## Why the legacy conclusion is not reliable

1. The rule baseline beats the majority baseline by only ~10 accuracy points and
   achieves that by predicting OTHER for 45 of 51 rows.
2. ruBERT collapsed to a single class (OBLIGATION for 40/51 rows). Its test
   accuracy is below the four-class random baseline (~0.25).
3. Zero-shot collapsed to PERMISSION for 45/51 rows. Its hypothesis template and
   Russian label descriptions were not calibrated for legal modality.
4. The validation set has no PROHIBITION examples, so model selection could not
   measure prohibition performance.
5. The labels are AI drafts. There is no independently adjudicated gold set.

## Consequence for v2

Do not carry the statement "rule-based is best" into the final report without
re-running all four approaches on the v2 dataset. The v2 plan uses a larger,
cleaned, LLM-annotated and human-audited dataset, a balanced document-level
split, and metrics that are not dominated by the OTHER class.
