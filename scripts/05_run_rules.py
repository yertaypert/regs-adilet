#!/usr/bin/env python3
"""Run the rule baseline on the validation and test partitions."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.evaluate import evaluate_predictions, save_metrics  # noqa: E402
from adilet.rules import extract_all  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_predictions(path: Path, rows: list[dict[str, str]], predictions: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "example_id", "doc_id", "text", "gold_label", "predicted_label",
        "confidence", "trigger", "actor_text", "deadline_text", "penalty_text",
        "correct",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row, prediction in zip(rows, predictions):
            writer.writerow({
                "example_id": row["example_id"],
                "doc_id": row["doc_id"],
                "text": row["text"],
                "gold_label": row["label"],
                **prediction,
                "correct": str(prediction["predicted_label"] == row["label"]),
            })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/rules"))
    parser.add_argument("--partitions", nargs="+", default=["validation", "test"])
    args = parser.parse_args()

    for partition in args.partitions:
        data_path = args.split_dir / f"{partition}.csv"
        if not data_path.is_file():
            print(f"ERROR: missing {data_path}", file=sys.stderr)
            return 2
        rows = read_rows(data_path)
        predictions = []
        for row in rows:
            result = extract_all(row["text"])
            predictions.append({
                "predicted_label": result["label"],
                "confidence": result["confidence"],
                "trigger": result["trigger"],
                "actor_text": result["actor_text"],
                "deadline_text": result["deadline_text"],
                "penalty_text": result["penalty_text"],
            })
        predicted_labels = [prediction["predicted_label"] for prediction in predictions]
        result = evaluate_predictions(rows, predicted_labels, "rules", partition)
        out = args.output_dir / partition
        write_predictions(out / "predictions.csv", rows, predictions)
        save_metrics(out / "metrics.json", result)
        print(
            f"{partition}: n={result['examples']} "
            f"acc={result['accuracy']:.4f} macroF1={result['macro_f1']:.4f} "
            f"weightedF1={result['weighted_f1']:.4f}"
        )
    print(f"Saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
