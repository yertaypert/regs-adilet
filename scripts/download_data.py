#!/usr/bin/env python3
"""Download the AdiletCodex v2.0 corpus into data/raw/.

The corpus is not committed to git. Run this once:

    uv run python scripts/download_data.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

URL = (
    "https://zenodo.org/records/23260689/files/adiletcodex.jsonl.gz"
    "?download=1"
)
DEST = Path("data/raw/adiletcodex.jsonl.gz")


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 0:
        print(f"Already present: {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
        return 0
    print(f"Downloading {URL}")
    print(f"Target: {DEST}")
    try:
        urllib.request.urlretrieve(URL, DEST)
    except Exception as exc:  # noqa: BLE001
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
