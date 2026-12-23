#!/usr/bin/env python3
"""Upsert the local backfill (data/, from backfill.py) into weathernext_runs.

Run once before the first retrain that uses WeatherNext, and again after any
re-backfill. Idempotent: rows are keyed by init_time.

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python load.py [--csv out.csv]

--csv writes the rows to a file instead (Postgres array syntax), for loading a
local test database with COPY.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from wnstore import VARIABLES, run_rows, upsert

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def read_all() -> list[dict]:
    runs = pd.read_parquet(DATA / "runs.parquet")
    for c in ("init", "ingested"):
        runs[c] = pd.to_datetime(runs[c], utc=True)
    rows = []
    for f in sorted(DATA.glob("wn3_point_*.parquet")):
        points = pd.read_parquet(f, columns=["init", "lead", *VARIABLES.values()])
        points["init"] = pd.to_datetime(points["init"], utc=True)
        month = run_rows(points, runs)
        print(f"  {f.name}: {len(month):,} runs", flush=True)
        rows += month
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    def arr(v):
        return "{" + ",".join("NULL" if x is None else repr(x) for x in v) + "}"

    cols = ["init_time", "ingested_at", "available_at", "source", *VARIABLES]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([arr(r[c]) if isinstance(r[c], list) else r[c] for c in cols])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    load_dotenv(HERE / ".env")
    rows = read_all()
    if args.csv:
        write_csv(rows, args.csv)
        print(f"{len(rows):,} runs written to {args.csv}")
    else:
        print(f"{upsert(rows):,} runs upserted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
