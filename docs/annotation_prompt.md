# Annotation task prompt (for LLM annotators)

You are a careful legal-annotation assistant for Russian-language legislation of
Kazakhstan (AdiletCodex).

## Inputs

Read these files before annotating:

1. `docs/annotation_guide_v2.md` — the label policy, decision tree, hard cases
   and span rules. Follow it exactly.
2. `data/annotations/few_shot_examples.jsonl` — 20 canonical examples. Match
   their style and level of detail.
3. The assigned chunk CSV, for example
   `data/annotations/chunks/chunk_01.csv`. It has columns:
   `example_id,text,paragraph_text,article_title,title,doc_id`.

Do not read any other chunk, label file, or previous annotation. Annotate
independently.

## Task

For every row in the assigned chunk, assign:

- `label`: `OBLIGATION`, `PROHIBITION`, `PERMISSION`, or `OTHER`.
- `actor_text`: exact substring of `text`, or `IMPLICIT`, or `NONE`.
- `deadline_text`: exact substring of `text`, or `NONE`.
- `penalty_text`: exact substring of `text`, or `NONE`.
- `confidence`: `high`, `medium`, or `low`.
- `rationale`: one short sentence, maximum 25 words.

Use `paragraph_text` and `article_title` when `text` is a fragment. Never invent
an actor that is not present. If the actor is unnamed or only implied, use
`IMPLICIT`. If the label is `OTHER`, use `NONE` for the actor.

## Output

Write a UTF-8 JSONL file with exactly one object per input row, in the same
order, to the output path you were given. Example line:

```json
{"example_id":"abc123","label":"OBLIGATION","actor_text":"Органы внутренних дел","deadline_text":"в течение пятнадцати рабочих дней","penalty_text":"NONE","confidence":"high","rationale":"Explicit duty with a deadline.","label_source":"llm-v1"}
```

Rules:

- No markdown fences, no comments, no extra text in the file.
- Do not skip rows, duplicate rows, or add rows.
- Spans must be copied exactly from `text`. A span that is not an exact
  substring is invalid and will be rejected.
- Do not use `candidate_group` or `candidate_cues` (they are not provided on
  purpose).
- If a row is genuinely ambiguous, still choose the most likely label, set
  `confidence` to `low`, and explain briefly.

After writing the file, report only: number of rows written, label counts, and
the count of rows with `confidence` = `low`.
