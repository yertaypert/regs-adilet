# Adilet Legal Information Extractor

A research prototype for extracting **legal modality** (obligation, prohibition,
permission, other) and candidate **actors, deadlines and penalties** from
Russian-language legislation of Kazakhstan. The source corpus is
[AdiletCodex v2.0](https://doi.org/10.5281/zenodo.23260689).

This is a student research project, not legal advice and not a production
compliance system.

## What changed in v2

The first iteration used 250 AI-drafted labels, a 51-row test set that was 63%
`OTHER`, and four approaches that were not comparable (the learned models had
collapsed to a single class). The v2 pipeline fixes that:

- a clean 1,700-sentence candidate pool from 194 legal acts;
- LLM annotation with a written policy, 20 few-shot examples, double annotation
  of 200 rows (Cohen's κ = 0.953) and a 150-row audit queue with the 9
  disagreement/uncertain rows human-audited;
- a document-level 70/15/15 split with no act appearing in two partitions;
- the same data, metrics and test set for all four approaches;
- macro-F1 with document-level bootstrap confidence intervals and McNemar tests;
- separate evaluation of actor, deadline and penalty span extraction.

The old experiments are preserved in `docs/legacy_results.md` and in the local
`archive/` directory (not tracked by git).

## Deliverables

- `REPORT.md` / `REPORT.pdf` — project report.
- `slides/adilet_defense.pptx` / `.pdf` — 12-slide defense deck with speaker notes.
- `demo/` — live demo with tokenization, confidence, top-3 and spans.
- `results/comparison.md`, `results/external_comparison.md`, `results/span_eval.md` — results.
- `results/figures/` — training curves, confusion matrices, per-class F1 and architecture.
- `results/checkpoints.json`, `results/efficiency.json` — checkpoint and resource records.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/download_data.py
```

The corpus is written to `data/raw/adiletcodex.jsonl.gz` (about 50 MB) and is
git-ignored.

## Demo

```bash
# interactive live demo for the defense: paste a sentence, get a prediction
.venv/bin/python demo/live_demo.py

# batch demo: 10 examples with tokenization, confidence, top-3 and spans
uv run python demo/run_demo.py

# one sentence, non-interactive
uv run python demo/run_demo.py --text "Запрещается курение в зданиях государственных органов."
```

The live demo accepts pasted text and commands such as `:examples`,
`:example N`, `:paste` and `:file`. Test sentences are in
`demo/live_examples.txt` and `demo/live_examples.jsonl`. See `demo/README.md`.

Both scripts load the three ruBERT seed checkpoints if present and fall back to
the rule baseline otherwise.

## Results

- `REPORT.md` / `REPORT.pdf` — project report.
- `results/comparison.md` — four-model comparison with bootstrap CIs and McNemar tests.
- `results/external_comparison.md` — re-annotated external 250-row test.
- `results/span_eval.md` — actor/deadline/penalty extraction.
- `results/figures/` — training curves, confusion matrices, per-class F1, architecture diagram.
- `results/training_history/` — per-seed ruBERT training histories.
- `results/checkpoints.json` — seed paths, best epochs, SHA256 and parameter counts.
- `results/efficiency.json` — hardware, training time, latency and throughput.

## Pipeline

```bash
# 1. Build the clean candidate pool (~1,700 rows, 194 acts)
uv run python scripts/01_build_pool_v2.py

# 2. Split into annotation chunks and a 20-row pilot
uv run python scripts/02_make_chunks.py

# 3. Annotate chunks (see docs/annotation_prompt.md), then merge and validate
uv run python scripts/03_merge_annotations.py

# 4. Double annotation, kappa and adjudication (after the first pass)
uv run python scripts/03b_double_annotate.py
uv run python scripts/03c_adjudicate.py

# 5. Document-level 70/15/15 split
uv run python scripts/04_make_splits.py

# 6. Four approaches
uv run python scripts/05_run_rules.py
# (omit the OFFLINE variables on a fresh machine so the NLI model can download)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/06_run_zero_shot.py
uv run python scripts/06b_reprocess_zero_shot.py
uv run python scripts/07_run_tfidf.py
uv run python scripts/08_train_rubert.py --seeds 42 43 44

# 7. Aggregate results, spans and external test
uv run python scripts/09_evaluate_all.py
uv run python scripts/11_eval_spans.py
uv run python scripts/16_error_analysis.py --predictions experiments/rubert/test/predictions.csv
uv run python scripts/18_predict_rubert_external.py
uv run python scripts/19_combine_external.py
```

## Annotation policy

See `docs/annotation_guide_v2.md`. Key decisions:

- `PROHIBITION` forbids an actor from doing something.
- `OBLIGATION` imposes a required action **or a binding function** on an actor.
  `Правительство обеспечивает...` is an obligation.
- `PERMISSION` grants a right, option or authorization.
- `OTHER` covers definitions, scope, classifications, legal consequences,
  descriptions, mere jurisdiction allocation and editorial notes.
- `не вправе` is a prohibition; `не обязан` and `не подлежит` are `OTHER`.
- Spans must be exact substrings of the sentence, or `NONE` / `IMPLICIT`.

## Repository structure

```text
data/
  raw/                 downloaded corpus (git-ignored)
  annotations/
    pool_v2.csv        clean candidate pool
    chunks/            annotation inputs and LLM outputs
    splits/            train / validation / test
src/adilet/
  text.py              corpus loading, cleaning, sentence splitting
  schema.py            labels, columns, span validation
  rules.py             rule baseline + span heuristics
  splits.py            document-level stratified split
  evaluate.py          metrics, bootstrap, McNemar
scripts/               numbered pipeline steps
experiments/           saved predictions and metrics per approach
results/               comparison tables, figures, training history, checkpoints
demo/                  polished inference demo and expected outputs
slides/                editable PPTX and PDF defense deck
docs/                  annotation guide, prompt, legacy audit, methodology
models/                trained weights (git-ignored)
```

## Human audit status

The 150-row audit queue is in `data/annotations/audit_150.csv`. **9 rows have
been audited** — the seven disagreements plus two additional rows — and all nine
labels changed (8 train, 1 test). The remaining 141 agreed rows were accepted.

To audit more rows, fill `human_label` following
`data/annotations/AUDIT_INSTRUCTIONS.md`, then run:

```bash
uv run python scripts/03d_apply_audit.py
uv run python scripts/14_refresh_splits.py
uv run python scripts/05_run_rules.py
uv run python scripts/07_run_tfidf.py
uv run python scripts/20_reevaluate_predictions.py
uv run python scripts/09_evaluate_all.py
```

The audit overrides the LLM label where `human_label` is filled. Leave
`human_label` blank to accept the first annotator's label.

## Evaluation

- Primary metric: **macro-F1 over the four classes**.
- Secondary: accuracy, weighted-F1, normative-vs-OTHER F1, per-class F1.
- Uncertainty: document-level bootstrap 95% intervals (rows within an act are
  correlated, so resampling rows would understate uncertainty).
- Pairwise comparison: exact McNemar test against the rule baseline.
- Spans: exact match and token-level F1 on rows with a positive gold span.

## Label provenance and limitations

- The 1,500+ labels are LLM-generated; 9 rows are human-audited. The labels are
  **not** independently double-annotated legal gold labels.
- The ruBERT ensemble was trained before the 9-row audit. Only 8 of its 1,191
  training labels changed, and its predictions were re-scored on the audited
  test labels. The other models were retrained/re-evaluated after the audit.
- The corpus provides legal text and metadata, not gold obligation/actor/
  deadline annotations.
- Actor and deadline extraction is heuristic; actor spans are not dependency-
  parsed.
- The corpus is Russian-only in this project. Kazakh and English are out of scope.
- No deadline is inferred when the text has no explicit deadline.
- Results describe agreement with the annotated reference set, not legal truth.

## Dataset citation

Mukhsimbayev, B., Pak, A., & Kuralbayev, A. (2026). *AdiletCodex: A Trilingual
(Kazakh-Russian-English) Article-Level Corpus of the Codes and Laws of
Kazakhstan* (Version 2.0) [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.23260689

Dataset compilation is released under CC BY 4.0. The underlying texts are from
the official legal information system Adilet; verify current wording and status
on the official source.
