# Extracting Legal Modality, Actors and Deadlines from Kazakhstan Legislation

## Abstract

This project studies sentence-level legal information extraction from Russian-
language legislation of Kazakhstan. We build a 1,700-sentence dataset from
AdiletCodex v2.0, annotate it with a written policy, and compare four
approaches on the same document-level split: lexical rules, zero-shot NLI,
TF-IDF + logistic regression, and fine-tuned ruBERT-tiny2. Fine-tuned
ruBERT-tiny2 is the strongest approach on the held-out test set, with a
macro-F1 of 0.884 (95% CI 0.832–0.927). Lexical rules are a strong zero-training
baseline (0.804), TF-IDF is close to the rules (0.788), and zero-shot NLI is much
weaker (0.384). The dataset and code are included in the repository, with the
limitations of LLM-assisted annotation documented explicitly.

## 1. Introduction

Legal texts contain duties, prohibitions, permissions, responsible actors,
deadlines and sanctions. A practical extractor should identify the modality of a
provision, the actor who bears it, and any explicit time limit or penalty. This
is useful for compliance checking, legal analytics and access-to-justice tools.

The project focuses on Kazakhstan and on Russian, the most widely used language
in the Adilet corpus. The corpus provides legal text and metadata but no gold
labels for modality, actors or deadlines. The main contributions are:

1. a reproducible pipeline that turns AdiletCodex into a clean sentence-level
   annotation pool;
2. a documented annotation policy and an LLM-assisted annotation process with
   double annotation and a human-audited subset;
3. a fair comparison of four approaches on the same data and split;
4. a separate evaluation of actor, deadline and penalty span extraction.

### 1.1 Task definition

- **Input:** one Russian sentence from an Adilet legal act, plus its article
  title and paragraph context.
- **Output:** one modality label (`OBLIGATION`, `PROHIBITION`, `PERMISSION`,
  `OTHER`), an actor span, an explicit deadline span, an explicit penalty span,
  and the supporting sentence.
- **Labels:** `OBLIGATION` = required action or binding function; `PROHIBITION`
  = forbidden conduct; `PERMISSION` = granted right/option/authorization;
  `OTHER` = definition, scope, classification, consequence, description or
  editorial note.
- **Unit:** sentence. The model does not merge clauses across sentences.
- **Success criteria:** primary macro-F1 on the held-out test set; secondary
  per-class F1, normative-vs-`OTHER` F1, and a statistically significant
  improvement over the rule baseline. Span extraction is exploratory.
- **Intended users:** legal researchers, compliance analysts and
  access-to-justice teams working with Kazakhstan legislation. The output is a
  research candidate, not legal advice.
- **Scope:** Russian only; explicit deadlines only; no inference of missing
  actors or dates.

## 2. Related work

Legal information extraction is typically framed as norm-type classification,
event extraction, or span extraction for parties, obligations and temporal
expressions. Domain-pretrained encoders such as LEGAL-BERT show that legal text
benefits from in-domain pretraining [1], and benchmarks such as LexGLUE make
legal classification comparable across tasks [2]. Contract-provision corpora
such as LEDGAR [3] and document-level entailment datasets such as ContractNLI
[4] are close relatives of our modality task: they classify what a legal clause
does rather than only what it says.

Rule-based systems remain competitive on legal modality because the category is
signalled by a small set of modal lexemes. Neural approaches need substantially
more labelled data than the 1,191 training sentences available here. Zero-shot
NLI is attractive for low-resource settings [5], and multilingual NLI models
such as XNLI-trained encoders provide a ready cross-lingual starting point [6],
but the approach is known to be sensitive to label verbalisation and class
priors. Our contribution is a Russian/Kazakhstan-specific dataset and a fair
comparison of lexical rules, zero-shot NLI, classical TF-IDF and a small
fine-tuned Russian transformer on the same document-level split.

## 3. Data

### 3.1 Corpus

AdiletCodex v2.0 [7] is a trilingual article-level corpus parsed from the
official Adilet system. The raw file is JSONL with one article record per line:
**65,807 records from 343 acts**. Each record contains fields such as `doc_id`,
`doc_type`, `lang`, `title`, `article_id`, `article_no`, `article_title`,
`paragraphs` and `url`; `paragraphs` is a list of objects with `id`, `number` and
`text`. We use the article and paragraph text plus the document/article metadata
for traceability. The Russian subset contains **22,112 article records**.

| Raw corpus | Value |
|---|---:|
| Article records | 65,807 |
| Acts | 343 |
| Russian article records | 22,112 |
| Final annotated sentences | 1,700 |
| Final legal acts | 194 |

The dataset compilation is released under CC BY 4.0; the underlying texts come
from the official Adilet system and should be verified there for current wording.

### 3.2 Sampling

The 250 documents used in the legacy experiment were excluded, so the v2 pool
comes from different legal acts. We removed pure editorial paragraphs, tables,
embedded newlines and exact duplicate sentences, and kept sentences of 40–1,000
characters with at least one Cyrillic character and a digit ratio ≤ 0.25.
Near-duplicate leakage across splits was not measured; this is listed as a
limitation.

Candidate strata were built from high-recall lexical cues: obligation,
prohibition, permission and random control. The strata are sampling metadata,
not labels, and were not shown to the annotators.

Final pool: **1,700 sentences from 194 legal acts**.

### 3.3 Annotation policy

The label set is `OBLIGATION`, `PROHIBITION`, `PERMISSION`, `OTHER`. The policy
is actor-centric. Binding functions count as obligations: `Правительство
обеспечивает...` is `OBLIGATION`. Definitions, scope, classifications, legal
consequences, descriptions, mere jurisdiction allocation and editorial notes are
`OTHER`. `не вправе` is a prohibition; `не обязан` and `не подлежит` are
`OTHER` unless a specific actor's conduct is forbidden.

Each row also has three spans: `actor_text` (exact noun phrase, `IMPLICIT`, or
`NONE`), `deadline_text` (exact temporal phrase or `NONE`) and `penalty_text`
(exact sanction phrase or `NONE`).

One policy choice matters for the external test: passive possibility
constructions such as `могут быть обжалованы` or `могут создаваться` are
`OTHER` unless the sentence grants a named actor an option. The legacy draft
labels often treated such constructions as `PERMISSION`. This explains part of
the distribution shift in the re-annotated external set.

### 3.4 Annotation process and agreement

A 20-row pilot was reviewed before scaling. The remaining rows were annotated by
12 independent LLM agents in 150-row chunks. Every output was validated
automatically; spans that were not exact substrings were rejected.

A stratified 200-row sample (50 per class, document-balanced) was annotated
independently by four second-pass agents:

- **Cohen's κ = 0.953**
- raw agreement = **96.5%**
- exact span agreement on rows with the same label: actor 94.3%, deadline
  99.0%, penalty 99.5%.

A 150-row human audit file was generated from all seven disagreements plus 143
agreed or uncertain rows (`data/annotations/audit_150.csv`). The reviewer audited
**9 rows** — the seven disagreements plus two additional rows — and changed every
one of them (8 train rows and 1 test row). The remaining 141 agreed rows were
accepted without change. The audit labels override the LLM label where the
reviewer disagrees; rows not audited keep the LLM label.

The ruBERT ensemble was trained before this 9-row audit. Only 8 of its 1,191
training labels changed, and its predictions were re-scored against the audited
test labels. This is a small label-snapshot mismatch, not a retraining of the
final model.

### 3.5 Dataset statistics

| Label | Rows | Share |
|---|---:|---:|
| OBLIGATION | 417 | 24.5% |
| PROHIBITION | 392 | 23.1% |
| PERMISSION | 295 | 17.4% |
| OTHER | 596 | 35.1% |
| **Total** | **1,700** | **100%** |

### 3.6 Split

Whole legal acts are assigned to train/validation/test, so no act appears in two
partitions. The split is 70/15/15 and is balanced by label:

- **Train:** 1,191 rows / 136 acts — OBLIGATION 292, PROHIBITION 275,
  PERMISSION 206, OTHER 418.
- **Validation:** 255 rows / 29 acts — OBLIGATION 62, PROHIBITION 59,
  PERMISSION 45, OTHER 89.
- **Test:** 254 rows / 29 acts — OBLIGATION 63, PROHIBITION 58, PERMISSION 44,
  OTHER 89.

### 3.7 Dataset card (summary)

| Field | Value |
|---|---|
| Name | Adilet Russian legal-modality v2 |
| Source | AdiletCodex v2.0 (Zenodo DOI 10.5281/zenodo.23260689) |
| License | Dataset compilation: CC BY 4.0; underlying texts: official Adilet |
| Language / domain | Russian; Kazakhstan legislation |
| Unit | Sentence with article title and paragraph context |
| Size | 1,700 sentences from 194 legal acts |
| Labels | `OBLIGATION`, `PROHIBITION`, `PERMISSION`, `OTHER` |
| Spans | Actor, explicit deadline, explicit penalty |
| Annotation | LLM-assisted, written policy, 20 few-shot examples; double annotation of 200 rows (κ = 0.953); 9 rows human-audited |
| Splits | Document-level 70/15/15; 1,191 / 255 / 254 rows |
| Intended use | Research and education on legal NLP; not legal advice |
| Known limitations | LLM labels, 9 audited rows, Russian only, sentence-level, explicit deadlines only, near-duplicate leakage not measured |

## 4. Methods

### 4.1 Rule baseline

Transparent lexical patterns for prohibition, obligation and permission, with
explicit handling of `не вправе`, `не обязан`, `не подлежит`, `может быть` and
`может` + infinitive. No training. Patterns were fixed before test evaluation.

### 4.2 Zero-shot NLI

`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` with short Russian
verbalisations (`обязанность`, `запрет`, `разрешение`, `описание`). The raw NLI
model is biased toward OBLIGATION, so we apply prior correction (divide scores
by training priors) and predict `OTHER` when its corrected score exceeds a
threshold tuned on validation macro-F1. Long verbalisations were also tried and
were worse on validation (0.305 vs 0.387), so the short variant was selected
before test evaluation.

### 4.3 TF-IDF + logistic regression

Word 1–2 grams plus character 3–5 grams, `class_weight="balanced"`. `C` is
selected on validation macro-F1 from `{0.1, 0.3, 1, 3, 10}`; the selected value
is 3.0.

### 4.4 ruBERT-tiny2

`cointegrated/rubert-tiny2`, input `article_title + sentence`, inverse-square-
root class weights, label smoothing 0.05, early stopping on validation
macro-F1, mean softmax over three seeds.

### 4.5 Architecture and information flow

![End-to-end pipeline and ruBERT input flow](results/figures/architecture.png)

The end-to-end flow is: raw AdiletCodex JSONL → filtering and exact dedupe →
sentence pool → LLM annotation and audit → document-level split → four models →
evaluation → demo. The ruBERT path is: `article_title + sentence` → WordPiece
tokenizer → token IDs, attention mask and padded batch (maximum 256 tokens) →
ruBERT-tiny2 encoder (29,195,020 parameters) → 4-class classification head →
softmax → label and confidence. Actor, deadline and penalty spans are extracted
by the rule module, not by the transformer.

### 4.6 Training configuration

| Component | Setting |
|---|---|
| ruBERT base | `cointegrated/rubert-tiny2`; 29,195,020 parameters; 116.8 MB fp32 |
| ruBERT input | Article title + sentence; WordPiece; max length 256; dynamic padding; attention mask |
| Optimizer / schedule | AdamW; LR 2e-5; weight decay 0.01; linear warmup 10% |
| Batch / epochs | Batch 16; up to 10 epochs; early stopping patience 3 |
| Loss / regularization | Cross-entropy with inverse-square-root class weights; label smoothing 0.05; gradient clipping 1.0 |
| Checkpoint rule | Best validation macro-F1; mean softmax over seeds 42, 43, 44 |
| Best epochs | Seed 42: 8; seed 43: 6; seed 44: 9 |
| TF-IDF | Word 1–2 grams + character 3–5 grams; 72,074 features; `C=3`; `class_weight="balanced"`; `lbfgs`; max 5,000 iterations |
| Zero-shot | `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`; short Russian verbalisations; prior correction; `OTHER` threshold 0.36 selected on validation |
| Hardware | AMD Ryzen 7 5800HS, 16 threads, 15 GB RAM, CPU only |
| Training time | ≈28 minutes for three seeds (≈9 minutes per seed); peak RSS ≈2.1 GB |
| Inference | ruBERT 5.7 ms/row for one seed, ≈17 ms/row for the three-seed ensemble; TF-IDF 0.44 ms/row |

All learned models use the training partition only. Validation selects
hyperparameters and checkpoints. Test is evaluated once.

## 5. Evaluation

- Primary metric: macro-F1 over the four classes.
- Secondary: accuracy, weighted-F1, per-class P/R/F1, binary normative-vs-OTHER
  F1.
- Uncertainty: 1,000-sample document-level bootstrap 95% intervals.
- Pairwise comparison: exact McNemar test against the rule baseline.
- Spans: exact match and token-level F1 on rows with a positive gold span.

## 6. Results

### 6.1 Main comparison

| Model | Macro-F1 (95% CI) | W-F1 | NormF1 |
|---|---|---:|---:|
| Majority | — | 0.182 | 0.00 |
| Rules | 0.804 (0.749–0.848) | 0.791 | 0.86 |
| TF-IDF | 0.788 (0.741–0.834) | 0.788 | 0.87 |
| Zero-shot | 0.384 (0.326–0.438) | 0.418 | 0.74 |
| ruBERT | **0.884 (0.832–0.927)** | **0.877** | **0.92** |

The test set has 254 rows from 29 acts. Accuracy: ruBERT 0.878, rules 0.795,
TF-IDF 0.787, zero-shot 0.425. NormF1 is binary normative-vs-`OTHER` F1;
per-class P/R/F1 is in the next table.

### 6.2 Per-class F1 (test)

| Model | OBLIGATION | PROHIBITION | PERMISSION | OTHER |
|---|---:|---:|---:|---:|
| Majority | 0.000 | 0.000 | 0.000 | 0.519 |
| Rules | 0.735 | 0.902 | 0.845 | 0.733 |
| TF-IDF | 0.772 | 0.818 | 0.775 | 0.785 |
| Zero-shot | 0.358 | 0.571 | 0.075 | 0.530 |
| ruBERT | **0.807** | **0.958** | **0.918** | **0.854** |

### 6.3 Training curves and checkpoint selection

The per-seed histories are saved in `results/training_history/`. Stars mark the
epoch selected by validation macro-F1.

Best epochs and validation scores: seed 42 — epoch 8, macro-F1 0.866,
accuracy 0.863; seed 43 — epoch 6, 0.879, 0.875; seed 44 — epoch 9, 0.867,
0.863. The checkpoint rule is “highest validation macro-F1, patience 3.” Seed
43 stopped early at epoch 9; its best checkpoint is epoch 6. The three selected
checkpoints are averaged by mean softmax. The test set was not used for
checkpoint selection.

![Training loss per epoch](results/figures/rubert_train_loss.png)

![Validation macro-F1 per epoch](results/figures/rubert_val_macro_f1.png)

### 6.4 Confusion matrix

![ruBERT test confusion matrix](results/figures/rubert_confusion_matrix.png)

![Rule baseline test confusion matrix](results/figures/rules_confusion_matrix.png)

ruBERT classifies 48/63 obligations, 57/58 prohibitions, 39/44 permissions and
79/89 `OTHER` rows correctly. The main errors are 12 OBLIGATION → OTHER, 7
OTHER → OBLIGATION, 4 PERMISSION → OTHER and 3 OTHER → PROHIBITION. The rule
baseline makes the same kinds of errors more often: 16 OBLIGATION → OTHER, 8
OTHER → PROHIBITION, 8 OTHER → PERMISSION and 9 OTHER → OBLIGATION.

### 6.5 Statistical comparison

Exact McNemar tests on the test set:

- Rules vs TF-IDF: 38 rows where rules are correct and TF-IDF wrong, 36 the
  reverse; **p = 0.908**. The difference is not significant.
- Rules vs zero-shot: 116 vs 22; **p < 0.001**. The rule baseline is
  significantly better.
- Rules vs ruBERT: 8 vs 29; **p = 0.00075**. ruBERT is significantly better.
- TF-IDF vs ruBERT: 18 vs 41; **p = 0.0038**. ruBERT is significantly better.
- Zero-shot vs ruBERT: 9 vs 124; **p < 0.001**. ruBERT is significantly better.

### 6.6 External test

The 250 legacy rows were re-annotated under the v2 policy and used as an
independent external test (different legal acts, 61 OBLIGATION / 9 PROHIBITION /
24 PERMISSION / 156 OTHER):

| Model | n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| Rules | 250 | 0.760 | 0.696 | 0.732 |
| TF-IDF | 250 | 0.720 | 0.614 | 0.716 |
| Zero-shot | 250 | 0.432 | 0.365 | 0.436 |
| ruBERT | 250 | **0.796** | **0.742** | **0.790** |

The external distribution is much more `OTHER`-heavy and contains only nine
prohibitions, so macro-F1 is lower and prohibition estimates are unstable. The
ranking is unchanged: ruBERT leads (0.742), followed by rules (0.696), TF-IDF
(0.614) and zero-shot (0.365). The drop from the main test is partly a
distribution shift: many legacy rows contain passive possibility constructions
that the v2 policy labels `OTHER` but the old draft labels often treated as
`PERMISSION`.

### 6.7 Span extraction

Rule-based spans on the test set:

| Span | Positive rows | Exact match | Mean token F1 | Detection rate |
|---|---:|---:|---:|---:|
| Actor | 96 | 0.323 | 0.509 | 0.740 |
| Deadline | 25 | 0.160 | 0.563 | 0.720 |
| Penalty | 1 | 0.000 | 0.583 | 1.000 |

Actor and deadline spans are the main remaining weakness. Exact-match scores are
sensitive to span boundaries; token-level F1 is more informative. Penalties are
rare in the sampled sentences: only one test row contains an explicit sanction.
Penalties usually appear in separate consequence articles rather than in the
same sentence as the obligation.

### 6.8 Error analysis

The best model (ruBERT) makes 31 errors on 254 test rows; the rule baseline
makes 51. ruBERT's largest confusion pairs are:

- OBLIGATION → OTHER: 12
- OTHER → OBLIGATION: 7
- PERMISSION → OTHER: 4
- OTHER → PROHIBITION: 3
- OBLIGATION → PERMISSION: 2
- PROHIBITION → OTHER: 1

The rule baseline has the same pattern but more errors: 16 OBLIGATION → OTHER,
9 OTHER → OBLIGATION, 8 OTHER → PROHIBITION, 8 OTHER → PERMISSION. The core
difficulty is the boundary between a binding function and a mere description,
and the boundary between a right and an obligation. Zero-shot NLI collapses
permission into obligation/prohibition: permission F1 is only 0.075.

### 6.9 Correct and incorrect examples

**Correct — OBLIGATION (confidence 0.84).** “Ведомственные архивы обязаны
обеспечить перевод архивных документов ... в электронную форму.” Gold and
predicted label are both `OBLIGATION`; the explicit `обязаны обеспечить` is
decisive.

**Correct — PROHIBITION (0.90).** “Запрещается реализация этилового спирта и
алкогольной продукции, не соответствующих требованиям технических
регламентов.” Gold and predicted label are both `PROHIBITION`; the impersonal
`запрещается` is decisive.

**Correct — OTHER (0.77).** “Основными целями настоящего Закона являются
регулирование правовых отношений ...” Gold and predicted label are both
`OTHER`; this is a statement of purpose, not a duty.

**Error — OBLIGATION → OTHER (0.68).** “Регистрация лиц ... производится ... в
срок, не превышающий тридцати календарных дней ...” The sentence imposes an
implicit duty, but the model reads it as a procedural description.

**Error — OTHER → OBLIGATION (0.72).** “Просрочка в доставке багажа исчисляется
с двадцати четырех часов ...” This is a calculation rule, not a duty.

**Error — PERMISSION → OTHER (0.47).** “Общественные объединения могут иметь
свою символику (флаг, гимн, эмблему) ...” `могут иметь` grants a right, but the
model reads it as a description.

Some disagreements are genuinely ambiguous at the policy boundary (passive
`может быть` constructions), but the examples above are clear model errors.

## 7. Discussion

The rule baseline is strong because legal modality in Russian is signalled by a
small, stable set of modal lexemes. This is not a bug in the evaluation: the
annotation policy is semantic, and the annotators did not see the sampling cues.
It is a genuine property of the domain at this level of granularity.

TF-IDF learns the same cues plus contextual n-grams and comes close to the rule
baseline, but does not surpass it with 1,191 training sentences. The difference
is not statistically significant.

Zero-shot NLI is not competitive. The model is biased toward the generic
normative label, never learns that permission is a distinct class, and is
sensitive to the verbalisation. Prior correction and thresholding improve it
from about 0.33 to 0.384 macro-F1, but cannot fix the missing permission signal.

Fine-tuned ruBERT-tiny2 is the best approach. With only 1,191 training
sentences, it learns both the lexical cues and the contextual difference
between a binding function and a description. Its per-class F1 is 0.807 for
OBLIGATION, 0.958 for PROHIBITION, 0.918 for PERMISSION and 0.854 for OTHER.
The three seeds reach 0.866, 0.879 and 0.867 validation macro-F1; averaging
their softmax outputs gives 0.878 validation and 0.884 test macro-F1 on the
audited test labels. The ensemble is not a cosmetic improvement: ruBERT beats
both rules and TF-IDF significantly on the exact McNemar test.

The remaining 31 test errors are concentrated in OBLIGATION → OTHER (12),
OTHER → OBLIGATION (7) and PERMISSION → OTHER (4). These are the genuinely
difficult cases: implicit duties expressed by present-tense verbs, enumerated
fragments whose governing verb is outside the sentence, and descriptions that
look like duties. Permission and prohibition are much easier.

A practical reading is that lexical rules are an excellent first baseline and a
transparent fallback, but a small domain-specific transformer is worth the
annotation effort once ~1,000 labelled sentences are available.

## 8. Ethics and responsible use

This is a research prototype, not legal advice. The output can be wrong,
incomplete or outdated; users must verify the current wording on the official
Adilet system and consult a qualified lawyer before acting.

The labels are LLM-generated with only a 9-row human audit. LLM annotators can
encode lexical and cultural biases, and the agreement statistic (κ = 0.953) is
agreement between models, not proof of legal correctness. The dataset contains
public legislation, but legal texts can mention natural and legal persons;
downstream users should avoid republishing personal data.

Automated compliance decisions should keep a human in the loop. The system
should be used to prioritize documents for review, not to issue legal
conclusions. The dataset compilation is CC BY 4.0; the code is provided for
academic use in this repository. Training and inference were CPU-only with a
29.2M-parameter model, so the computational footprint is modest.

## 9. Limitations

- Labels are LLM-generated; 9 rows (all disagreements plus two additional rows)
  were human-audited. They are not independently adjudicated legal gold labels.
- The ruBERT ensemble was trained before the 9-row audit; 8 training labels
  changed, and the ensemble was re-scored on the audited test labels rather than
  retrained.
- The test set has 254 rows from 29 acts. Confidence intervals are reported.
- Actor and deadline extraction uses heuristics; actor spans are not dependency-
  parsed.
- Only Russian is covered.
- The corpus is a snapshot; the law may have changed.
- Penalties are too rare in sentence-level samples to evaluate reliably.
- The external test has a different label distribution and only nine
  prohibitions.

## 10. Conclusion

On a 254-sentence, 29-act test set, fine-tuned ruBERT-tiny2 is the best of the
four approaches (macro-F1 0.884), significantly better than lexical rules
(0.804) and TF-IDF (0.788); zero-shot NLI is far behind (0.384). The result
suggests that a small domain-specific transformer is worth the annotation
effort once about a thousand labelled sentences are available, while carefully
written lexical rules remain a strong, explainable zero-training baseline.
Improving actor and deadline extraction, expanding the dataset to rarer classes
and consequence articles, and auditing more of the 150-row queue are the main
next steps.

## 11. Reproducibility

All steps are numbered under `scripts/`. The corpus is downloaded by
`scripts/download_data.py`; the pool is built by `scripts/01_build_pool_v2.py`;
chunks are annotated with `docs/annotation_prompt.md` and merged by `03`;
double annotation and the audit queue are produced by `03b`/`03c`; the audit is
applied by `03d`; splits are refreshed by `04` and `14`; the four models are run
by `05`–`08`; the zero-shot scores are calibrated by `06b`; existing predictions
are re-scored against the final labels by `20`; the comparison is produced by
`09_evaluate_all.py`; spans and external tests are evaluated by `11`, `15`,
`18` and `19`.

Environment: Python 3.11.15, PyTorch 2.15.0, Transformers 5.24.1, scikit-learn
1.9.1; dependencies are pinned in `pyproject.toml` and `uv.lock`. The ruBERT
training histories are tracked in `results/training_history/`. The checkpoint
manifest `results/checkpoints.json` records the seed directories, best epochs,
parameter count, model size and SHA256 of each `model.safetensors`. Weights are
git-ignored; retrain with:

```bash
uv run python scripts/08_train_rubert.py --seeds 42 43 44 --learning-rate 2e-5
```

`results/efficiency.json` records hardware, training time, inference latency,
throughput and TF-IDF feature count. All report figures are generated by
`scripts/21_build_evidence.py` and `scripts/22_build_architecture_figure.py`
and saved in `results/figures/`.

### 11.1 Requirements coverage

| Guideline requirement | Where it is addressed |
|---|---|
| Problem, task, input/output, success criteria | §1, §1.1 |
| Dataset source, license, labels, distribution, splits | §3.1–3.7 |
| Preprocessing and tokenization | §3.2, §4.5–4.6 |
| Architecture and information flow | §4.5, `results/figures/architecture.png` |
| Training configuration, optimizer, scheduler, seeds | §4.6, §6.3, `results/checkpoints.json` |
| Loss/metric curves and checkpoint selection | §6.3, `results/figures/` |
| Held-out metrics, per-class results, CIs | §5, §6.1–6.2 |
| Baselines and statistical comparison | §6.1, §6.5 |
| Confusion matrix and error analysis | §6.4, §6.8–6.9 |
| External test and span analysis | §6.6–6.7 |
| Limitations and ethics | §8–9 |
| Reproducibility, environment, checkpoints | §11, `scripts/`, `uv.lock` |
| Demo and inference | `src/adilet/extract.py`, `demo/` |

## References

[1] Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., &
Androutsopoulos, I. (2020). LEGAL-BERT: The Muppets straight out of Law School.
*Findings of EMNLP 2020*, 2898–2904. arXiv:2010.02559.

[2] Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I.,
Katz, D. M., & Aletras, N. (2022). LexGLUE: A Benchmark Dataset for Legal
Language Understanding in English. *Proceedings of ACL 2022*, 4310–4330.
arXiv:2110.00976.

[3] Tuggener, D., von Däniken, P., Peetz, T., & Cieliebak, M. (2020). LEDGAR: A
Large-Scale Multi-label Corpus for Text Classification of Legal Provisions in
Contracts. *Proceedings of LREC 2020*, 1235–1241.

[4] Koreeda, Y., & Manning, C. D. (2021). ContractNLI: A Dataset for
Document-level Natural Language Inference for Contracts. *Findings of EMNLP
2021*, 1907–1919. arXiv:2110.01799.

[5] Yin, W., Hay, J., & Roth, D. (2019). Benchmarking Zero-shot Text
Classification: Datasets, Evaluation and Entailment Approach. *Proceedings of
EMNLP-IJCNLP 2019*, 3914–3923. arXiv:1909.00161.

[6] Conneau, A., Rinott, R., Lample, G., Williams, A., Bowman, S. R., Schwenk,
H., & Stoyanov, V. (2018). XNLI: Evaluating Cross-lingual Sentence
Representations. *Proceedings of EMNLP 2018*, 2475–2485. arXiv:1809.05053.

[7] Mukhsimbayev, B., Pak, A., & Kuralbayev, A. (2026). *AdiletCodex: A
Trilingual (Kazakh-Russian-English) Article-Level Corpus of the Codes and Laws
of Kazakhstan* (Version 2.0) [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.23260689
