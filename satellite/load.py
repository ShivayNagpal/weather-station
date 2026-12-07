#!/usr/bin/env python3
"""Upsert backfilled CSV rows (from backfill.py) into satellite_frames.

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python load.py data/frames-*.csv
"""

from __future__ import annotations

import csv
import sys

from sw.reduce import FEATURES
from sw.store import upsert


def read(path: str) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["reducer_version"] = int(r["reducer_version"])
        for c in FEATURES:
            r[c] = float(r[c]) if r.get(c) not in (None, "") else None
    return rows


def main(paths: list[str]) -> int:
    total = 0
    for p in paths:
        rows = read(p)
        total += upsert(rows)
        print(f"  {p}: {len(rows):,} rows upserted", flush=True)
    print(f"{total:,} rows upserted")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
