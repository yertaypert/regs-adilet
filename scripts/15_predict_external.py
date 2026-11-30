#!/usr/bin/env python3
"""Evaluate the rule and TF-IDF models on the re-annotated external 250 set."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.evaluate import evaluate_predictions, save_metrics  # noqa: E402
from adilet.rules import extract_all  # noqa: E402
from adilet.schema import LABELS  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_text(row: dict[str, str]) -> str:
    title = (row.get("article_title") or "").strip()
    text = (row.get("text") or "").strip()
    return f"{title}. {text}" if title else text


def write_predictions(path: Path, rows: list[dict[str, str]], predictions: list[str],
                      extra: dict[str, list] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = extra or {}
    fields = ["example_id", "doc_id", "text", "gold_label", "predicted_label", "correct"] + list(extra)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for index, (row, prediction) in enumerate(zip(rows, predictions)):
            record = {
                "example_id": row["example_id"],
                "doc_id": row["doc_id"],
                "text": row["text"],
                "gold_label": row["label"],
                "predicted_label": prediction,
                "correct": str(prediction == row["label"]),
            }
            for key, values in extra.items():
                record[key] = values[index]
            writer.writerow(record)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path,
                        default=Path("data/annotations/splits/external_test_250.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    args = parser.parse_args()

    rows = read_rows(args.data)
    results = {}

    # Rules.
    rule_predictions = [extract_all(row["text"])["label"] for row in rows]
    rule_result = evaluate_predictions(rows, rule_predictions, "rules", "external")
    write_predictions(args.output_dir / "rules" / "external" / "predictions.csv",
                      rows, rule_predictions)
    save_metrics(args.output_dir / "rules" / "external" / "metrics.json", rule_result)
    results["rules"] = rule_result

    # TF-IDF.
    model_path = args.output_dir / "tfidf" / "tfidf_logreg.joblib"
    if model_path.is_file():
        model = joblib.load(model_path)
        probabilities = model.predict_proba([build_text(row) for row in rows])
        classes = list(model.classes_)
        predictions = [classes[int(index)] for index in probabilities.argmax(axis=1)]
        result = evaluate_predictions(rows, predictions, "tfidf", "external")
        extra = {
            "max_probability": [float(value) for value in probabilities.max(axis=1)],
            **{
                f"prob_{label.lower()}": [
                    float(probabilities[i, classes.index(label)]) if label in classes else 0.0
                    for i in range(len(rows))
                ]
                for label in LABELS
            },
        }
        write_predictions(args.output_dir / "tfidf" / "external" / "predictions.csv",
                          rows, predictions, extra)
        save_metrics(args.output_dir / "tfidf" / "external" / "metrics.json", result)
        results["tfidf"] = result

    lines = [
        "# External test (re-annotated legacy 250 rows)",
        "",
        "| Model | n | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(
            f"| {name} | {result['examples']} | {result['accuracy']:.3f} | "
            f"{result['macro_f1']:.3f} | {result['weighted_f1']:.3f} |"
        )
    lines.append("")
    lines.append("Label distribution: " + json.dumps(
        {label: sum(1 for row in rows if row["label"] == label) for label in LABELS},
        ensure_ascii=False,
    ))
    output = Path("results/external_comparison.md")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
