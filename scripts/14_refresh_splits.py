#!/usr/bin/env python3
"""Refresh split CSVs from the final annotation table without changing doc assignment."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import SPLIT_COLUMNS  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path,
                        default=Path("data/annotations/annotations_1700_final.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    args = parser.parse_args()

    manifest = {
        row["doc_id"]: row["split"]
        for row in read_rows(args.split_dir / "split_manifest.csv")
    }
    rows = read_rows(args.annotations)
    parts: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    missing: Counter[str] = Counter()
    for row in rows:
        split = manifest.get(row["doc_id"])
        if split not in parts:
            missing[row["doc_id"]] += 1
            continue
        parts[split].append(row)
    for split, split_rows in parts.items():
        with (args.split_dir / f"{split}.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=SPLIT_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(split_rows)
    summary = {
        split: {
            "rows": len(split_rows),
            "documents": len({row["doc_id"] for row in split_rows}),
            "labels": dict(Counter(row["label"] for row in split_rows)),
            "review_status": dict(Counter(row.get("review_status", "") for row in split_rows)),
        }
        for split, split_rows in parts.items()
    }
    (args.split_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if missing:
        print(f"WARNING: {sum(missing.values())} rows have a doc_id not in the manifest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
