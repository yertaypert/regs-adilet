#!/usr/bin/env python3
"""Re-evaluate existing model predictions against the current split labels.

Use this after a label audit when you do not want to retrain. It updates each
predictions.csv with the current gold labels and rewrites the per-model metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.evaluate import evaluate_predictions  # noqa: E402

MODEL_DIRS = {
    "rules": Path("experiments/rules"),
    "zero_shot": Path("experiments/zero_shot_calibrated"),
    "tfidf": Path("experiments/tfidf"),
    "rubert": Path("experiments/rubert"),
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    parser.add_argument("--partitions", nargs="+", default=["validation", "test"])
    args = parser.parse_args()

    for model, model_dir in MODEL_DIRS.items():
        for partition in args.partitions:
            predictions_path = model_dir / partition / "predictions.csv"
            metrics_path = model_dir / partition / "metrics.json"
            if not predictions_path.is_file():
                print(f"Skip missing {predictions_path}")
                continue
            split_rows = {
                row["example_id"]: row
                for row in read_rows(args.split_dir / f"{partition}.csv")
            }
            predictions = read_rows(predictions_path)
            updated = []
            for row in predictions:
                base = split_rows.get(row["example_id"])
                if base is None:
                    raise ValueError(f"{row['example_id']} is not in {partition}.csv")
                row["gold_label"] = base["label"]
                if "label" in row:
                    row["label"] = base["label"]
                row["correct"] = str(row.get("predicted_label") == base["label"])
                updated.append(row)
            write_rows(predictions_path, updated)

            result = evaluate_predictions(updated, [row["predicted_label"] for row in updated],
                                          model, partition)
            if metrics_path.is_file():
                old = json.loads(metrics_path.read_text(encoding="utf-8"))
                for key in ("threshold", "decision_rule", "train_priors", "model",
                            "label_verbalizations"):
                    if key in old:
                        result[key] = old[key]
            metrics_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"{model}/{partition}: n={result['examples']} "
                f"acc={result['accuracy']:.4f} macroF1={result['macro_f1']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
