#!/usr/bin/env python3
"""Merge the re-annotated legacy 250 rows into an external test set."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import CONFIDENCES, LABELS, SPLIT_COLUMNS, SPAN_IMPLICIT, SPAN_NONE  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(paths: list[Path]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    result[str(row["example_id"])] = row
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-dir", type=Path,
                        default=Path("data/annotations/external"))
    parser.add_argument("--out", type=Path,
                        default=Path("data/annotations/splits/external_test_250.csv"))
    parser.add_argument("--report", type=Path,
                        default=Path("data/annotations/external/merge_report.json"))
    args = parser.parse_args()

    inputs: list[dict[str, str]] = []
    for path in sorted(args.external_dir.glob("external_*.csv")):
        inputs.extend(read_rows(path))
    labels = read_jsonl(sorted(args.external_dir.glob("external_*_labels.jsonl")))
    print(f"Input rows: {len(inputs)}; annotations: {len(labels)}")

    output = []
    problems = []
    counts: Counter[str] = Counter()
    for row in inputs:
        annotation = labels.get(row["example_id"])
        if not annotation:
            problems.append(f"missing {row['example_id']}")
            continue
        label = str(annotation.get("label", "")).strip().upper()
        if label not in LABELS:
            problems.append(f"{row['example_id']} invalid label {label!r}")
            continue
        confidence = str(annotation.get("confidence", "")).strip().lower()
        if confidence not in CONFIDENCES:
            confidence = "medium"
        spans = {}
        for key in ("actor_text", "deadline_text", "penalty_text"):
            value = str(annotation.get(key, "")).strip()
            if value in (SPAN_NONE, SPAN_IMPLICIT) or value in row["text"]:
                spans[key] = value or SPAN_NONE
            else:
                spans[key] = SPAN_NONE
                problems.append(f"{row['example_id']} invalid {key}")
        output.append({
            "example_id": row["example_id"],
            "doc_id": row["doc_id"],
            "text": row["text"],
            "paragraph_text": row.get("paragraph_text", ""),
            "article_title": row.get("article_title", ""),
            "title": row.get("title", ""),
            "url": row.get("url", ""),
            "label": label,
            **spans,
            "confidence": confidence,
            "rationale": str(annotation.get("rationale", "")).strip(),
            "review_status": "llm_external",
        })
        counts[label] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output)
    args.report.write_text(
        json.dumps({
            "rows": len(output),
            "label_counts": dict(counts),
            "problems": problems,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(output)} external test rows -> {args.out}")
    print(f"Label counts: {dict(counts)}")
    if problems:
        print(f"WARNING: {len(problems)} problems; see {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
