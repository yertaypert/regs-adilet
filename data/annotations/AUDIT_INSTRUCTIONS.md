# Human audit instructions

**Status:** 9 of 150 rows have been audited and applied (7 disagreements + 2
additional rows; 8 train, 1 test). The remaining 141 agreed rows were accepted.
Use this file if you want to audit more rows later.

File: `data/annotations/audit_150.csv`

This sample contains:

- all 7 rows where the two independent LLM annotators disagreed (`agree = False`);
- 143 rows where they agreed, including the least confident ones.

Columns:

- `text` — the sentence to label.
- `paragraph_text`, `article_title` — context if the sentence is a fragment.
- `first_label`, `first_confidence`, `first_rationale` — annotator 1.
- `second_label`, `second_confidence`, `second_rationale` — annotator 2.
- `agree` — whether the two annotators agreed.
- `priority` — `1_disagreement` for the rows worth reviewing first, otherwise
  `2_agreement`.
- `suggested_label` — filled only when they agreed.
- `human_label` — **you fill this only when you disagree**.
- `human_notes` — optional short reason.

## What to do

1. Read `text`, then `paragraph_text` / `article_title` if needed.
2. Use the policy in `docs/annotation_guide_v2.md`.
3. If you agree with `first_label`, leave `human_label` blank.
4. If you disagree, write exactly one of:
   `OBLIGATION`, `PROHIBITION`, `PERMISSION`, `OTHER`.
5. Pay special attention to the 7 `agree = False` rows. They are mostly:
   - impersonal `могут создаваться` / `может быть` (usually `OTHER` unless a
     named actor is granted an option);
   - `не может быть назначено лицо` / `не может быть лицо` (eligibility status,
     usually `OTHER` under the v2 policy);
   - `назначается` / `наделяется полномочиями` (binding function or grant of
     authority);
   - budget-table fragments where the imperative verb is outside the sentence
     (usually `OTHER`).
6. Do not edit other columns and do not change `example_id`.

After saving the CSV, run:

```bash
uv run python scripts/03d_apply_audit.py
```

This writes `data/annotations/annotations_1700_final.csv` and
`data/annotations/audit_report.json` with your agreement rate and the list of
changed labels.
