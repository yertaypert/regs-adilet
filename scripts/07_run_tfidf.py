#!/usr/bin/env python3
"""TF-IDF (word + character) + logistic regression baseline.

C is selected on validation macro-F1; the test set is evaluated once with the
selected model trained on the training partition only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.evaluate import evaluate_predictions, save_metrics  # noqa: E402
from adilet.schema import LABELS  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_text(row: dict[str, str]) -> str:
    title = (row.get("article_title") or "").strip()
    text = (row.get("text") or "").strip()
    return f"{title}. {text}" if title else text


def make_pipeline(c_value: float, seed: int) -> Pipeline:
    features = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            lowercase=True,
            sublinear_tf=True,
            min_df=1,
            max_features=100000,
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            sublinear_tf=True,
            min_df=2,
            max_features=100000,
        )),
    ])
    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5000,
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline([("features", features), ("clf", classifier)])


def macro_f1(rows: list[dict[str, str]], predictions: list[str]) -> float:
    from sklearn.metrics import f1_score
    true = [row["label"] for row in rows]
    return float(f1_score(true, predictions, labels=list(LABELS), average="macro", zero_division=0))


def write_predictions(path: Path, rows: list[dict[str, str]], predictions: list[str],
                      probabilities: np.ndarray, classes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    index = {label: i for i, label in enumerate(classes)}
    fields = [
        "example_id", "doc_id", "text", "gold_label", "predicted_label",
        "correct", "max_probability",
    ] + [f"prob_{label.lower()}" for label in LABELS]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row, prediction, probability in zip(rows, predictions, probabilities):
            writer.writerow({
                "example_id": row["example_id"],
                "doc_id": row["doc_id"],
                "text": row["text"],
                "gold_label": row["label"],
                "predicted_label": prediction,
                "correct": str(prediction == row["label"]),
                "max_probability": float(probability.max()),
                **{
                    f"prob_{label.lower()}": float(probability[index[label]])
                    if label in index else 0.0
                    for label in LABELS
                },
            })


def top_features(model: Pipeline, top_n: int = 15) -> dict[str, list[str]]:
    feature_names = model.named_steps["features"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_
    classes = list(model.named_steps["clf"].classes_)
    result: dict[str, list[str]] = {}
    for class_index, label in enumerate(classes):
        order = np.argsort(coef[class_index])[::-1][:top_n]
        result[label] = [str(feature_names[i]) for i in order]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/tfidf"))
    parser.add_argument("--c-values", nargs="+", type=float, default=[0.1, 0.3, 1.0, 3.0, 10.0])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    parts = {
        name: read_rows(args.split_dir / f"{name}.csv")
        for name in ("train", "validation", "test")
    }
    train_texts = [build_text(row) for row in parts["train"]]
    train_labels = [row["label"] for row in parts["train"]]

    best = {"c": None, "macro_f1": -1.0, "model": None}
    for c_value in args.c_values:
        model = make_pipeline(c_value, args.seed)
        model.fit(train_texts, train_labels)
        predictions = model.predict([build_text(row) for row in parts["validation"]]).tolist()
        value = macro_f1(parts["validation"], predictions)
        print(f"C={c_value:<5} validation macro-F1={value:.4f}")
        if value > best["macro_f1"]:
            best = {"c": c_value, "macro_f1": value, "model": model}

    model = best["model"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "tfidf_logreg.joblib")

    for partition in ("validation", "test"):
        rows = parts[partition]
        probabilities = model.predict_proba([build_text(row) for row in rows])
        classes = list(model.classes_)
        predictions = [classes[int(index)] for index in probabilities.argmax(axis=1)]
        result = evaluate_predictions(rows, predictions, "tfidf", partition)
        result["selected_c"] = best["c"]
        result["validation_macro_f1_at_selection"] = best["macro_f1"]
        out = args.output_dir / partition
        write_predictions(out / "predictions.csv", rows, predictions, probabilities, classes)
        save_metrics(out / "metrics.json", result)
        print(
            f"{partition}: n={result['examples']} acc={result['accuracy']:.4f} "
            f"macroF1={result['macro_f1']:.4f} weightedF1={result['weighted_f1']:.4f}"
        )

    metadata = {
        "model": "TF-IDF word(1,2)+char_wb(3,5) + LogisticRegression",
        "selected_c": best["c"],
        "validation_macro_f1_at_selection": best["macro_f1"],
        "class_weight": "balanced",
        "seed": args.seed,
        "top_features": top_features(model),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
