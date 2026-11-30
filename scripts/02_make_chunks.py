#!/usr/bin/env python3
"""Split the v2 pool into annotation chunks and a small pilot chunk."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

CHUNK_COLUMNS = [
    "example_id", "text", "paragraph_text", "article_title", "title", "doc_id",
]


def read_pool(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_chunk(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CHUNK_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, default=Path("data/annotations/pool_v2.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/annotations/chunks"))
    parser.add_argument("--chunk-size", type=int, default=150)
    parser.add_argument("--pilot-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rows = read_pool(args.pool)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    # Use a diverse pilot: one row per document where possible.
    pilot: list[dict[str, str]] = []
    seen_docs: set[str] = set()
    for row in rows:
        if row["doc_id"] not in seen_docs:
            pilot.append(row)
            seen_docs.add(row["doc_id"])
        if len(pilot) >= args.pilot_size:
            break
    pilot_ids = {row["example_id"] for row in pilot}
    remaining = [row for row in rows if row["example_id"] not in pilot_ids]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_chunk(args.out_dir / "pilot_20.csv", pilot)

    manifest = {"pilot": [row["example_id"] for row in pilot], "chunks": {}}
    for index in range(0, len(remaining), args.chunk_size):
        chunk = remaining[index:index + args.chunk_size]
        name = f"chunk_{index // args.chunk_size + 1:02d}"
        write_chunk(args.out_dir / f"{name}.csv", chunk)
        manifest["chunks"][name] = [row["example_id"] for row in chunk]

    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Pilot rows: {len(pilot)} -> {args.out_dir / 'pilot_20.csv'}")
    print(f"Annotation chunks: {len(manifest['chunks'])} x {args.chunk_size}")
    print(f"Remaining rows: {len(remaining)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
