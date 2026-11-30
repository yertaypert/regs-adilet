#!/usr/bin/env python3
"""Zero-shot multilingual NLI baseline with a validation-calibrated OTHER rule."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.evaluate import evaluate_predictions, save_metrics  # noqa: E402
from adilet.schema import LABELS  # noqa: E402

SHORT_LABELS = {
    "OBLIGATION": "обязанность",
    "PROHIBITION": "запрет",
    "PERMISSION": "разрешение",
    "OTHER": "описание",
}
LONG_LABELS = {
    "OBLIGATION": "обязанность совершить действие или выполнить требование",
    "PROHIBITION": "запрет на совершение действия или недопустимость поведения",
    "PERMISSION": "право, разрешение или возможность совершить действие",
    "OTHER": (
        "описание, определение, правовое последствие или отсылочная норма "
        "без обязанности, запрета или права"
    ),
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def model_text(row: dict[str, str]) -> str:
    title = (row.get("article_title") or "").strip()
    text = (row.get("text") or "").strip()
    return f"{title}. {text}" if title else text


def predict_scores(clf, rows: list[dict[str, str]], label_map: dict[str, str],
                   hypothesis_template: str, batch_size: int) -> list[dict[str, float]]:
    candidate_texts = [label_map[label] for label in LABELS]
    reverse = {value: key for key, value in label_map.items()}
    texts = [model_text(row) for row in rows]
    outputs = clf(
        texts,
        candidate_labels=candidate_texts,
        hypothesis_template=hypothesis_template,
        multi_label=False,
        batch_size=batch_size,
    )
    if isinstance(outputs, dict):
        outputs = [outputs]
    scores: list[dict[str, float]] = []
    for result in outputs:
        scores.append({
            reverse[label]: float(score)
            for label, score in zip(result["labels"], result["scores"])
        })
    return scores


def apply_threshold(scores: list[dict[str, float]], threshold: float) -> list[str]:
    predictions = []
    for row in scores:
        top = max(LABELS, key=lambda label: row.get(label, 0.0))
        if top != "OTHER" and row.get(top, 0.0) < threshold:
            top = "OTHER"
        predictions.append(top)
    return predictions


def macro_f1(rows: list[dict[str, str]], predictions: list[str]) -> float:
    from sklearn.metrics import f1_score
    true = [row["label"] for row in rows]
    return float(f1_score(true, predictions, labels=list(LABELS), average="macro", zero_division=0))


def write_predictions(path: Path, rows: list[dict[str, str]], predictions: list[str],
                      scores: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "example_id", "doc_id", "text", "gold_label", "predicted_label",
        "correct", "score_obligation", "score_prohibition", "score_permission",
        "score_other",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row, prediction, score in zip(rows, predictions, scores):
            writer.writerow({
                "example_id": row["example_id"],
                "doc_id": row["doc_id"],
                "text": row["text"],
                "gold_label": row["label"],
                "predicted_label": prediction,
                "correct": str(prediction == row["label"]),
                "score_obligation": score.get("OBLIGATION", 0.0),
                "score_prohibition": score.get("PROHIBITION", 0.0),
                "score_permission": score.get("PERMISSION", 0.0),
                "score_other": score.get("OTHER", 0.0),
            })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/zero_shot"))
    parser.add_argument(
        "--model", default="MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
        help="Multilingual NLI checkpoint (MiniLMv2 is cached locally)",
    )
    parser.add_argument("--labels", choices=["short", "long"], default="short")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--partitions", nargs="+", default=["validation", "test"])
    args = parser.parse_args()

    try:
        from transformers import pipeline
    except ImportError as exc:
        print(f"ERROR: transformers is required: {exc}", file=sys.stderr)
        return 2

    label_map = SHORT_LABELS if args.labels == "short" else LONG_LABELS
    hypothesis_template = "Данный фрагмент законодательства выражает {}."

    print(f"Loading zero-shot model: {args.model}")
    clf = pipeline("zero-shot-classification", model=args.model, device=-1)

    data: dict[str, list[dict[str, str]]] = {}
    scores: dict[str, list[dict[str, float]]] = {}
    for partition in args.partitions:
        path = args.split_dir / f"{partition}.csv"
        if not path.is_file():
            print(f"ERROR: missing {path}", file=sys.stderr)
            return 2
        data[partition] = read_rows(path)
        print(f"Scoring {partition}: {len(data[partition])} rows")
        scores[partition] = predict_scores(
            clf, data[partition], label_map, hypothesis_template, args.batch_size
        )

    # Calibrate the OTHER threshold on validation.
    threshold = 0.0
    if "validation" in data:
        candidates = [i / 100 for i in range(0, 91, 5)]
        best = (-1.0, 0.0)
        for candidate in candidates:
            predictions = apply_threshold(scores["validation"], candidate)
            value = macro_f1(data["validation"], predictions)
            if value > best[0]:
                best = (value, candidate)
        threshold = best[1]
        print(f"Selected threshold={threshold:.2f} (validation macro-F1={best[0]:.4f})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for partition in args.partitions:
        predictions = apply_threshold(scores[partition], threshold)
        result = evaluate_predictions(data[partition], predictions, "zero_shot", partition)
        result["threshold"] = threshold
        result["model"] = args.model
        result["label_verbalizations"] = label_map
        out = args.output_dir / partition
        write_predictions(out / "predictions.csv", data[partition], predictions, scores[partition])
        save_metrics(out / "metrics.json", result)
        print(
            f"{partition}: n={result['examples']} acc={result['accuracy']:.4f} "
            f"macroF1={result['macro_f1']:.4f} weightedF1={result['weighted_f1']:.4f}"
        )
    (args.output_dir / "threshold.json").write_text(
        json.dumps({"threshold": threshold, "model": args.model, "labels": args.labels},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
