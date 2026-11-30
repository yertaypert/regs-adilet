# Technical documentation — index

Start here if you are reviewing the technical part of the project.

## Core documents

- [Project report](../REPORT.md) — task, data, annotation, architecture, training, results, limitations.
- [Methodology](methodology.md) — sampling, annotation policy, split, models, training evidence, evaluation, threats to validity.
- [README](../README.md) — setup, pipeline commands, repository structure, demo.

## Dataset and annotation

- Dataset card: [REPORT.md §3.7](../REPORT.md).
- [Annotation guide](annotation_guide_v2.md) — label definitions, decision tree, span rules.
- [Annotation prompt](annotation_prompt.md) — instructions used for LLM-assisted annotation.
- [Data pool and splits](../data/annotations/).
- [Legacy experiment audit](legacy_results.md) — why the old results were not reliable.

## Model and training

- Architecture diagram: [results/figures/architecture.png](../results/figures/architecture.png).
- Standalone architecture slide: [slides/rubert_architecture.pptx](../slides/rubert_architecture.pptx).
- Training configuration: [REPORT.md §4.6](../REPORT.md).
- Training curves: [`results/figures/`](../results/figures/).
- [Checkpoint manifest](../results/checkpoints.json) — seed paths, best epochs, SHA256, parameter count.
- [Efficiency measurements](../results/efficiency.json) — hardware, training time, latency, throughput.

## Evaluation and demo

- [Four-model comparison](../results/comparison.md).
- [External test](../results/external_comparison.md).
- [Span evaluation](../results/span_eval.md).
- [Demo instructions](../demo/README.md) and [live demo](../demo/live_demo.py).
- [Defense slides](../slides/adilet_defense.pptx).

## Reproducibility

- Environment: `pyproject.toml`, `uv.lock`.
- Setup and pipeline: [README](../README.md#pipeline).
- Checkpoints and large files: `results/checkpoints.json`; model weights are git-ignored and regenerated with `scripts/08_train_rubert.py`.
