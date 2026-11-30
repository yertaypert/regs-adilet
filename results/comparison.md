# Model comparison

### validation

| Model | n | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Normative P/R/F1 |
|---|---:|---:|---|---:|---|
| majority | 255 | 0.349 | — | 0.181 | 0.00/0.00/0.00 |
| rules | 255 | 0.792 | 0.798 (0.747–0.846) | 0.788 | 0.86/0.87/0.86 |
| zero_shot | 255 | 0.420 | 0.387 (0.314–0.453) | 0.412 | 0.72/0.69/0.71 |
| tfidf | 255 | 0.784 | 0.785 (0.728–0.838) | 0.784 | 0.90/0.83/0.87 |
| rubert | 255 | 0.875 | 0.878 (0.827–0.920) | 0.873 | 0.91/0.92/0.92 |

### Per-class F1 — validation

| Model | OBLIGATION | PROHIBITION | PERMISSION | OTHER |
|---|---:|---:|---:|---:|
| majority | 0.000 | 0.000 | 0.000 | 0.517 |
| rules | 0.714 | 0.882 | 0.851 | 0.746 |
| zero_shot | 0.385 | 0.530 | 0.145 | 0.486 |
| tfidf | 0.780 | 0.817 | 0.765 | 0.775 |
| rubert | 0.857 | 0.937 | 0.876 | 0.841 |

### test

| Model | n | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Normative P/R/F1 |
|---|---:|---:|---|---:|---|
| majority | 254 | 0.350 | — | 0.182 | 0.00/0.00/0.00 |
| rules | 254 | 0.795 | 0.804 (0.749–0.848) | 0.791 | 0.85/0.88/0.86 |
| zero_shot | 254 | 0.425 | 0.384 (0.326–0.438) | 0.418 | 0.75/0.73/0.74 |
| tfidf | 254 | 0.787 | 0.788 (0.741–0.834) | 0.788 | 0.91/0.84/0.87 |
| rubert | 254 | 0.878 | 0.884 (0.832–0.927) | 0.877 | 0.94/0.90/0.92 |

### Per-class F1 — test

| Model | OBLIGATION | PROHIBITION | PERMISSION | OTHER |
|---|---:|---:|---:|---:|
| majority | 0.000 | 0.000 | 0.000 | 0.519 |
| rules | 0.735 | 0.902 | 0.845 | 0.733 |
| zero_shot | 0.358 | 0.571 | 0.075 | 0.530 |
| tfidf | 0.772 | 0.818 | 0.775 | 0.785 |
| rubert | 0.807 | 0.958 | 0.918 | 0.854 |

### McNemar tests (test set)

```json
{
  "rules_vs_zero_shot": {
    "a_correct_b_wrong": 116,
    "a_wrong_b_correct": 22,
    "p_value": 1.2786465900402677e-16
  },
  "rules_vs_tfidf": {
    "a_correct_b_wrong": 38,
    "a_wrong_b_correct": 36,
    "p_value": 0.9075606176124987
  },
  "rules_vs_rubert": {
    "a_correct_b_wrong": 8,
    "a_wrong_b_correct": 29,
    "p_value": 0.0007528970600105822
  },
  "zero_shot_vs_tfidf": {
    "a_correct_b_wrong": 19,
    "a_wrong_b_correct": 111,
    "p_value": 5.322966858469463e-17
  },
  "zero_shot_vs_rubert": {
    "a_correct_b_wrong": 9,
    "a_wrong_b_correct": 124,
    "p_value": 5.3820924789250584e-27
  },
  "tfidf_vs_rubert": {
    "a_correct_b_wrong": 18,
    "a_wrong_b_correct": 41,
    "p_value": 0.0037937056353716074
  }
}
```