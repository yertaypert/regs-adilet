#!/usr/bin/env python3
"""Create the document-level 70/15/15 split from the adjudicated annotations."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import LABELS  # noqa: E402
from adilet.splits import split_rows, split_summary, write_splits  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path,
                        default=Path("data/annotations/annotations_1700.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/annotations/splits"))
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--require-rows", type=int, default=1400)
    args = parser.parse_args()

    rows = read_rows(args.input)
    valid: list[dict[str, str]] = []
    skipped = Counter()
    for row in rows:
        label = (row.get("label") or "").strip().upper()
        if label not in LABELS:
            skipped["blank_or_invalid_label"] += 1
            continue
        if not (row.get("example_id") or "").strip() or not (row.get("doc_id") or "").strip():
            skipped["missing_id"] += 1
            continue
        row["label"] = label
        valid.append(row)

    print(f"Input rows: {len(rows)}")
    print(f"Usable rows: {len(valid)}")
    print(f"Skipped: {dict(skipped)}")
    if len(valid) < args.require_rows:
        print(f"ERROR: need at least {args.require_rows} labelled rows, got {len(valid)}",
              file=sys.stderr)
        return 1

    ratios = {
        "train": 1.0 - args.test_ratio - args.validation_ratio,
        "validation": args.validation_ratio,
        "test": args.test_ratio,
    }
    parts, assignment = split_rows(valid, ratios, args.seed)
    write_splits(parts, args.out_dir, assignment)
    summary = split_summary(parts)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    total = len(valid)
    for split in ("train", "validation", "test"):
        share = len(parts[split]) / total
        target = ratios[split]
        if abs(share - target) > 0.05:
            print(f"WARNING: {split} row share {share:.3f} deviates from {target:.3f}")
    print(f"Saved splits to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
