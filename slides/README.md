# Defense deck

Files:

- `adilet_defense.pptx` — editable 13-slide deck with speaker notes.
- `adilet_defense.pdf` — presentation-ready rendering.
- `rubert_architecture.pptx` / `.pdf` — standalone one-slide ruBERT
  architecture for Q&A or an appendix. Same visual style as the main deck.

## Timing (≈9:50, 10-minute limit)

| Slide | Topic | Time |
|---|---|---:|
| 1 | Title | 0:30 |
| 2 | Problem and task definition | 0:55 |
| 3 | Data source and shape | 0:25 |
| 4 | Annotation, labels and splits | 0:30 |
| 5 | Pipeline and preprocessing | 0:55 |
| 6 | Four approaches | 0:55 |
| 7 | Training methodology | 0:40 |
| 8 | Validation and checkpoint selection | 0:40 |
| 9 | Results | 0:55 |
| 10 | Per-class results and confusion matrix | 0:55 |
| 11 | Error analysis | 0:55 |
| 12 | Spans, external test, demo | 0:55 |
| 13 | Conclusion, limitations, next steps | 0:40 |

Speaker notes with talking points and likely questions are in the PPTX notes
pane. The PDF does not include notes.

## Before the defense

1. Open `adilet_defense.pptx`.
2. Add team member names to the title slide if required.
3. Check that the demo runs:
   `uv run python demo/run_demo.py`
4. Keep the demo backup open: `demo/expected_output.jsonl` and slide 12.
5. Rehearse once with a timer; the notes sum to about 9:50.

## Rebuild

```bash
uv run python scripts/21_build_evidence.py
uv run python scripts/22_build_architecture_figure.py
uv run python scripts/24_build_slides.py
uv run python scripts/25_build_architecture_slide.py
```
