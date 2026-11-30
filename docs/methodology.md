# Methodology

## Research question

Can a small, reproducible pipeline identify the legal modality of a Russian
sentence from Kazakhstan legislation, and can it extract the responsible actor,
an explicit deadline and an explicit penalty? Which of four approaches works
best on the same annotated data: lexical rules, zero-shot NLI, TF-IDF +
logistic regression, or a fine-tuned Russian BERT?

## Corpus and sampling

- Source: AdiletCodex v2.0: 65,807 article records from 343 acts; JSONL with
  one article record per line; 22,112 Russian article records.
- Key fields: `doc_id`, `doc_type`, `lang`, `title`, `article_id`,
  `article_no`, `article_title`, `paragraphs[].text`, `url`.
- Language: Russian only (`lang = rus`).
- Unit: one sentence from `paragraphs[].text`; `paragraphs` is a list of
  objects with `id`, `number` and `text`.
- Documents used in the legacy 250-row experiment were excluded, so the v2 pool
  comes from different legal acts.
- Pure editorial paragraphs (`Сноска`, `(исключен)`, `Примечание ИЗПИ`) were
  removed.
- Additional filters: 40–1,000 characters per sentence, no tables or embedded
  newlines, at least one Cyrillic character, digit ratio ≤ 0.25, exact-text
  deduplication.
- Candidate strata were built from high-recall lexical cues (obligation,
  prohibition, permission, random control). The strata are **sampling metadata
  only** and were never shown to annotators as labels.
- Final pool: **1,700 sentences from 194 legal acts**, with quotas of 460
  obligation-cue, 420 prohibition-cue, 420 permission-cue and 400 random-control
  sentences.

## Annotation policy

The full guide is `docs/annotation_guide_v2.md`. The policy is actor-centric:

- `PROHIBITION`: forbids an actor from doing something (`запрещается`,
  `не допускается`, `не вправе`, prohibitive `не может`).
- `OBLIGATION`: imposes a required action **or a binding function** on an actor
  (`обязан`, `должен`, `подлежит` when it means must be done, `возлагается`,
  imperative infinitives, binding competence statements).
- `PERMISSION`: grants a right, legal option, authorization or discretion
  (`вправе`, `имеет право`, `разрешается`, permission `может`).
- `OTHER`: definitions, scope, classifications, legal consequences,
  descriptions, mere jurisdiction allocation, editorial notes. Passive
  possibility constructions (`могут быть обжалованы`, `могут создаваться`) are
  `OTHER` unless the sentence grants a named actor an option.

Spans:

- `actor_text`: the exact noun phrase bearing the duty/right/prohibition, or
  `IMPLICIT`, or `NONE` for `OTHER`.
- `deadline_text`: the exact temporal phrase, or `NONE`.
- `penalty_text`: the exact sanction phrase, or `NONE`.

## Annotation process

1. A 20-row pilot was annotated and reviewed before scaling.
2. The remaining 1,680 rows were annotated by 12 independent LLM agents in
   150-row chunks. Each agent read the same written guide and the same 20
   few-shot examples, and did not see the sampling strata or other chunks.
3. Every output was validated automatically: one row per `example_id`, allowed
   labels, allowed confidence values, and exact-substring spans. Invalid spans
   were rejected, not silently corrected.
4. A stratified 200-row sample (50 per class, document-balanced) was annotated
   independently by four second-pass agents. Cohen's κ is reported as an
   agreement measure.
5. A 150-row audit file was generated from all disagreements plus uncertain or
   random agreements. The reviewer audited 9 rows (the seven disagreements plus
   two additional rows); all nine labels changed. The remaining 141 agreed rows
   were accepted. Those labels override the LLM label and are marked
   `human_audited`.

The labels are therefore **LLM-generated with a 9-row human-audited subset**,
not independently adjudicated gold labels. This is stated in every results
table. The ruBERT ensemble was trained before the audit; only 8 of its 1,191
training labels changed, and its predictions were re-scored on the audited test
labels rather than retrained.

## Split

- Whole documents are assigned to train/validation/test, so no legal act appears
  in two partitions.
- Ratio: 70/15/15.
- Assignment is greedy: documents are placed largest-first to approximate the
  global label and row targets.
- Result: 1,191 train / 255 validation / 254 test rows, 136/29/29 documents.
- Class shares are nearly identical across partitions (OBLIGATION ~24–25%,
  PROHIBITION ~23%, PERMISSION ~17–18%, OTHER ~35%).

## Models

1. **Rules**: transparent lexical patterns, with explicit handling of
   `не вправе`, `не обязан`, `не подлежит`, `может быть` and `может` +
   infinitive. No training. Patterns were fixed before test evaluation.
2. **Zero-shot NLI**: `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`, short
   Russian verbalizations, prior correction, with an `OTHER` threshold selected
   on validation macro-F1.
3. **TF-IDF + logistic regression**: word 1–2 grams plus character 3–5 grams,
   `class_weight="balanced"`, `C` selected on validation macro-F1.
4. **ruBERT-tiny2**: `cointegrated/rubert-tiny2`, title + sentence input,
   inverse-square-root class weights, label smoothing, early stopping on
   validation macro-F1, mean softmax over seeds.

All learned models are trained on the training partition only. Validation is
used for hyperparameter/checkpoint selection. Test is evaluated once.

## Training evidence and artifacts

- ruBERT: AdamW, LR 2e-5, weight decay 0.01, batch 16, up to 10 epochs, max
  length 256, linear warmup 10%, cross-entropy with inverse-square-root class
  weights, label smoothing 0.05, early stopping patience 3, seeds 42/43/44.
- Best epochs: seed 42 = 8, seed 43 = 6, seed 44 = 9. Selection rule: highest
  validation macro-F1.
- Hardware: AMD Ryzen 7 5800HS, 16 threads, 15 GB RAM, CPU only. Training time
  ≈28 minutes for three seeds; peak RSS ≈2.1 GB.
- Training histories: `results/training_history/`.
- Learning curves and confusion matrices: `results/figures/`.
- Checkpoint manifest (paths, best epochs, SHA256, parameter count):
  `results/checkpoints.json`.
- Efficiency measurements (latency, throughput, TF-IDF feature count):
  `results/efficiency.json`.
- Report and dataset card: `REPORT.md` (§3.7) and `REPORT.pdf`.
- Presentation deck: `slides/adilet_defense.pptx` / `.pdf`.
- Demo: `demo/README.md` and `demo/run_demo.py`.

## Evaluation

- Primary metric: macro-F1 over the four classes.
- Secondary: accuracy, weighted-F1, per-class precision/recall/F1, and binary
  normative-vs-`OTHER` F1.
- Uncertainty: 1,000-sample **document-level** bootstrap 95% intervals.
  Resampling rows would understate uncertainty because rows from the same act
  are correlated.
- Pairwise comparison: exact McNemar test against the rule baseline.
- Spans: exact match and token-level F1 on rows with a positive gold span, plus
  detection rate and implicit-actor accuracy.

## Threats to validity

- **Label noise**: LLM labels may encode the annotator's lexical biases. The
  double annotation and human audit quantify part of this, but do not eliminate
  it.
- **Circularity risk**: the annotators are LLMs, and one of the four approaches
  is a zero-shot LLM-based NLI model. The zero-shot model uses a different,
  small NLI checkpoint, not the annotator, but both are neural models.
- **Lexical bias**: legal modality is strongly cued by words such as `обязан`
  and `запрещается`. A high rule score is expected and is itself a finding.
- **Small test set**: 254 rows, 29 documents. Confidence intervals are reported.
- **Span boundaries**: actor spans are not dependency-parsed; exact-match span
  scores are sensitive to boundary choices.
- **Domain**: Russian only; results do not transfer automatically to Kazakh or
  English.
- **Temporal validity**: Adilet texts change. The corpus snapshot is not a
  guarantee of current law.
