#!/usr/bin/env python3
"""Evaluate the rule-based span extractor against the annotated spans."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.rules import extract_all  # noqa: E402
from adilet.schema import SPAN_IMPLICIT, SPAN_NONE  # noqa: E402

TOKEN_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9]+")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def token_f1(gold: str, pred: str) -> float:
    gold_tokens = Counter(TOKEN_RE.findall(gold.casefold()))
    pred_tokens = Counter(TOKEN_RE.findall(pred.casefold()))
    if not gold_tokens or not pred_tokens:
        return 0.0
    overlap = sum((gold_tokens & pred_tokens).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred_tokens.values())
    recall = overlap / sum(gold_tokens.values())
    return 2 * precision * recall / (precision + recall)


def evaluate_span(rows: list[dict[str, str]], key: str, predicted_key: str,
                  allow_implicit: bool) -> dict[str, Any]:
    exact = 0
    token_scores: list[float] = []
    positive = 0
    detected = 0
    implicit_rows = 0
    implicit_correct = 0
    none_rows = 0
    none_correct = 0
    examples: list[dict[str, str]] = []

    for row in rows:
        gold = (row.get(key) or "").strip()
        pred = (row.get(predicted_key) or "").strip()
        if gold == SPAN_IMPLICIT:
            implicit_rows += 1
            if pred == SPAN_IMPLICIT:
                implicit_correct += 1
            continue
        if gold in ("", SPAN_NONE):
            none_rows += 1
            if pred in ("", SPAN_NONE):
                none_correct += 1
            continue
        positive += 1
        if pred not in ("", SPAN_NONE, SPAN_IMPLICIT):
            detected += 1
        if pred == gold:
            exact += 1
        score = token_f1(gold, pred)
        token_scores.append(score)
        if len(examples) < 8 and score < 0.5:
            examples.append({"gold": gold, "pred": pred, "text": row["text"][:200]})

    return {
        "positive_rows": positive,
        "exact_match": exact,
        "exact_match_rate": exact / positive if positive else 0.0,
        "mean_token_f1": sum(token_scores) / len(token_scores) if token_scores else 0.0,
        "detection_rate": detected / positive if positive else 0.0,
        "implicit_rows": implicit_rows,
        "implicit_accuracy": implicit_correct / implicit_rows if implicit_rows else 0.0,
        "none_rows": none_rows,
        "none_accuracy": none_correct / none_rows if none_rows else 0.0,
        "error_examples": examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    parser.add_argument("--partition", default="test")
    parser.add_argument("--output", type=Path, default=Path("results/span_eval.json"))
    args = parser.parse_args()

    rows = read_rows(args.split_dir / f"{args.partition}.csv")
    for row in rows:
        prediction = extract_all(row["text"])
        row["pred_actor"] = prediction["actor_text"]
        row["pred_deadline"] = prediction["deadline_text"]
        row["pred_penalty"] = prediction["penalty_text"]
        row["pred_label"] = prediction["label"]

    all_rows = evaluate_span(rows, "actor_text", "pred_actor", allow_implicit=True)
    deadline = evaluate_span(rows, "deadline_text", "pred_deadline", allow_implicit=False)
    penalty = evaluate_span(rows, "penalty_text", "pred_penalty", allow_implicit=False)
    normative_rows = [row for row in rows if row["pred_label"] != "OTHER"]
    correct_modality = [row for row in rows if row["pred_label"] == row["label"]]

    result = {
        "partition": args.partition,
        "rows": len(rows),
        "actor": all_rows,
        "deadline": deadline,
        "penalty": penalty,
        "on_normative_predictions": {
            "rows": len(normative_rows),
            "actor": evaluate_span(normative_rows, "actor_text", "pred_actor", True),
            "deadline": evaluate_span(normative_rows, "deadline_text", "pred_deadline", False),
            "penalty": evaluate_span(normative_rows, "penalty_text", "pred_penalty", False),
        },
        "on_correct_modality": {
            "rows": len(correct_modality),
            "actor": evaluate_span(correct_modality, "actor_text", "pred_actor", True),
            "deadline": evaluate_span(correct_modality, "deadline_text", "pred_deadline", False),
            "penalty": evaluate_span(correct_modality, "penalty_text", "pred_penalty", False),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# Span extraction — {args.partition}",
        "",
        "| Span | Positive rows | Exact match | Mean token F1 | Detection rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("actor", "deadline", "penalty"):
        item = result[name]
        lines.append(
            f"| {name} | {item['positive_rows']} | {item['exact_match_rate']:.3f} | "
            f"{item['mean_token_f1']:.3f} | {item['detection_rate']:.3f} |"
        )
    lines.append("")
    lines.append(f"Implicit actor rows: {result['actor']['implicit_rows']}; "
                 f"correct: {result['actor']['implicit_accuracy']:.3f}")
    lines.append("")
    md_path = args.output.with_suffix(".md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {args.output} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
