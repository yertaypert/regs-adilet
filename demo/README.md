# Demo — Adilet legal extraction

This demo shows the full inference path: tokenization, modality prediction,
confidence, top-3 scores, and rule-based actor/deadline/penalty spans.

## Live defense demo (recommended)

Use the interactive script for the actual defense. It loads the three ruBERT
seeds once, then accepts pasted sentences.

```bash
.venv/bin/python demo/live_demo.py
```

Example session:

```text
> :example 1
...
PREDICTION
PROHIBITION  confidence 0.894
top-3: PROHIBITION 0.894 | PERMISSION 0.045 | OTHER 0.041
tokens: 38 / 256    truncated=False
spans: actor=IMPLICIT | deadline=NONE | penalty=NONE
expected: PROHIBITION | correct=True
```

Commands:

| Command | What it does |
|---|---|
| `:examples` | list the 15 bundled examples |
| `:example N` | run example N, including its expected label |
| `:paste` | paste a multi-line paragraph; finish with a line containing only `.` |
| `:file PATH` | run every non-empty line of a text file |
| `:help` | show commands |
| `:q` / `:quit` | exit |

You can also paste directly at the `> ` prompt. One line = one sentence.
For a paragraph, use `:paste` so it is joined into one input.

### Title syntax

The model was trained on `article_title + sentence`. To include a title in a
pasted line, use:

```text
Статья 27. Права и обязанности пользователей животным миром. || Запрещается незаконное вмешательство ...
```

Typed sentences without a title still work; predictions can differ slightly
because the title is missing.

### Example files

- `live_examples.txt` — plain text, one sentence per line, easy to copy.
- `live_examples.jsonl` — the same 15 examples with `article_title`,
  `expected_label` and a short note, used by `:examples` / `:example N`.
- `expected_output.jsonl` — recorded outputs of the older 10-example batch demo.

The live set has 15 examples: 13 are correct with article titles, and two are
deliberate failure cases (an implicit duty and a passive obligation). They are
placed last in `:examples`, so `:example 1` is a high-confidence success.

### Pre-flight

```bash
ls models/rubert-tiny2-legal/seed_*/
.venv/bin/python demo/live_demo.py
> :example 1
```

If `:example 1` prints `PROHIBITION` with confidence ≈ 0.894, you are ready.
If the checkpoints are missing, start with `--model rules`:

```bash
.venv/bin/python demo/live_demo.py --model rules
```

Use a terminal with 18–20 pt font and a dark background for projection.

## Run

```bash
# All 10 examples, human-readable
uv run python demo/run_demo.py

# Single sentence
uv run python demo/run_demo.py \
  --text "Запрещается курение в зданиях государственных органов." \
  --article-title "Статья 12. Ограничения в местах для курения"

# JSONL output for the slides / report
uv run python demo/run_demo.py --jsonl --output demo/expected_output.jsonl

# No model checkpoints available? Use the rule baseline
uv run python demo/run_demo.py --model rules
```

## What is shown

- the input sentence and article title;
- WordPiece token count, maximum length, truncation flag, and the first tokens;
- predicted label and confidence;
- top-3 labels and scores;
- actor, deadline and penalty spans;
- the expected label for the bundled examples and whether the prediction matches.

## Files

- `live_demo.py` — interactive demo for the defense.
- `live_examples.txt` — 15 plain-text test sentences, one per line.
- `live_examples.jsonl` — the same 15 examples with article titles and expected labels.
- `examples.jsonl` — the older 10-example batch set.
- `expected_output.jsonl` — recorded output of the older 10-example batch demo.
- `run_demo.py` — the non-interactive batch demo.

The live set contains two deliberate failure cases for discussion: an implicit
duty (`ext_01`) and a passive obligation (`demo_10`). They are last in
`:examples`; `:example 1` is a high-confidence success. With article titles,
13/15 live examples are correct.

## Model fallback

The script loads `models/rubert-tiny2-legal/seed_42`, `seed_43` and `seed_44`.
If those directories are missing, it prints a warning and falls back to the
rule baseline. To regenerate the checkpoints:

```bash
uv run python scripts/08_train_rubert.py --seeds 42 43 44 --learning-rate 2e-5
```
