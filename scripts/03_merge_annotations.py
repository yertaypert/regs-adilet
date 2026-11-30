#!/usr/bin/env python3
"""Merge chunk-level JSONL annotations, validate them and attach pool metadata."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import (  # noqa: E402
    ANNOTATION_COLUMNS,
    CONFIDENCES,
    LABELS,
    SPAN_IMPLICIT,
    SPAN_NONE,
)

REQUIRED = {
    "example_id", "label", "actor_text", "deadline_text", "penalty_text",
    "confidence", "rationale",
}


def read_pool(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["example_id"]: row for row in csv.DictReader(handle)}


def read_labels(paths: list[Path]) -> tuple[dict[str, dict], list[str]]:
    labels: dict[str, dict] = {}
    problems: list[str] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    problems.append(f"{path.name}:{line_number} invalid JSON: {exc}")
                    continue
                missing = REQUIRED - set(row)
                if missing:
                    problems.append(
                        f"{path.name}:{line_number} missing fields: {sorted(missing)}"
                    )
                    continue
                example_id = str(row["example_id"]).strip()
                if example_id in labels:
                    problems.append(f"duplicate annotation for {example_id}")
                    continue
                labels[example_id] = row
    return labels, problems


def valid_span(value: str, sentence: str, allow_implicit: bool) -> tuple[str, str | None]:
    value = (value or "").strip()
    if value == SPAN_NONE:
        return SPAN_NONE, None
    if value == SPAN_IMPLICIT:
        return (SPAN_IMPLICIT, None) if allow_implicit else (SPAN_NONE, "implicit_not_allowed")
    if not value:
        return SPAN_NONE, "empty_span"
    if value not in sentence:
        return SPAN_NONE, "span_not_exact_substring"
    return value, None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, default=Path("data/annotations/pool_v2.csv"))
    parser.add_argument("--labels-dir", type=Path,
                        default=Path("data/annotations/chunks"))
    parser.add_argument("--pattern", default="*_labels.jsonl")
    parser.add_argument("--output", type=Path,
                        default=Path("data/annotations/annotations_1700.csv"))
    parser.add_argument("--problems-output", type=Path,
                        default=Path("data/annotations/merge_problems.json"))
    args = parser.parse_args()

    pool = read_pool(args.pool)
    label_paths = sorted(args.labels_dir.glob(args.pattern))
    if not label_paths:
        print(f"ERROR: no label files matching {args.pattern} in {args.labels_dir}",
              file=sys.stderr)
        return 2
    labels, problems = read_labels(label_paths)
    print(f"Label files: {len(label_paths)}; unique annotations: {len(labels)}")

    merged: list[dict[str, str]] = []
    invalid_spans = Counter()
    missing_ids = sorted(set(pool) - set(labels))
    extra_ids = sorted(set(labels) - set(pool))
    label_counts: Counter[str] = Counter()
    confidence_counts: Counter[str] = Counter()

    for example_id, base in pool.items():
        row = dict(base)
        annotation = labels.get(example_id)
        if annotation is None:
            row.update({
                "label": "", "actor_text": "", "deadline_text": "",
                "penalty_text": "", "confidence": "", "rationale": "",
                "label_source": "", "review_status": "missing",
                "second_label": "", "second_confidence": "",
                "second_rationale": "", "human_label": "", "human_notes": "",
            })
            merged.append(row)
            continue

        label = str(annotation["label"]).strip().upper()
        if label not in LABELS:
            problems.append(f"{example_id}: invalid label {label!r}")
            label = ""
        confidence = str(annotation["confidence"]).strip().lower()
        if confidence not in CONFIDENCES:
            problems.append(f"{example_id}: invalid confidence {confidence!r}")
            confidence = ""

        normalized = label in {"OBLIGATION", "PROHIBITION", "PERMISSION"}
        actor, error = valid_span(annotation["actor_text"], base["text"], allow_implicit=normalized)
        if error:
            invalid_spans[f"actor:{error}"] += 1
        deadline, error = valid_span(annotation["deadline_text"], base["text"], allow_implicit=False)
        if error:
            invalid_spans[f"deadline:{error}"] += 1
        penalty, error = valid_span(annotation["penalty_text"], base["text"], allow_implicit=False)
        if error:
            invalid_spans[f"penalty:{error}"] += 1

        row.update({
            "label": label,
            "actor_text": actor,
            "deadline_text": deadline,
            "penalty_text": penalty,
            "confidence": confidence,
            "rationale": str(annotation["rationale"]).strip(),
            "label_source": str(annotation.get("label_source", "")).strip() or "unknown",
            "review_status": "llm",
            "second_label": "",
            "second_confidence": "",
            "second_rationale": "",
            "human_label": "",
            "human_notes": "",
        })
        label_counts[label] += 1
        confidence_counts[confidence] += 1
        merged.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANNOTATION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)

    summary = {
        "pool_rows": len(pool),
        "annotations": len(labels),
        "merged_rows": len(merged),
        "missing_ids": len(missing_ids),
        "extra_ids": len(extra_ids),
        "missing_id_sample": missing_ids[:20],
        "extra_id_sample": extra_ids[:20],
        "label_counts": dict(label_counts),
        "confidence_counts": dict(confidence_counts),
        "invalid_spans": dict(invalid_spans),
        "problems": problems,
    }
    args.problems_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in {"problems", "missing_id_sample", "extra_id_sample"}},
                     ensure_ascii=False, indent=2))
    if problems:
        print(f"WARNING: {len(problems)} problems; see {args.problems_output}")
    if missing_ids:
        print(f"WARNING: {len(missing_ids)} pool rows have no annotation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
