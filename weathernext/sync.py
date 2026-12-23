#!/usr/bin/env python3
"""Live ingest: copy every new WeatherNext 3 run at the roof into weathernext_runs.

Run every 15 minutes by .github/workflows/weathernext-ingest.yml. Each run lists
the runs Earth Engine holds for the trailing window, skips those already stored,
and fetches the rest. A run Earth Engine has not finished receiving (fewer than 48
hours on either grid) is left for the next tick, not stored half-empty.

Prints run times and counts only, never a forecast value: the Actions logs of
this repository are public, and Google's terms restrict republishing WeatherNext
data less than an hour old.

    EE_PROJECT=... SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python sync.py [--hours 72]

To test a Google credential without touching Supabase (needs only EE_PROJECT):

    GOOGLE_APPLICATION_CREDENTIALS=creds.json python sync.py --check
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from backfill import Incomplete, fetch_run, init_earth_engine
from probe import WN3_10KM, run_times
from wnstore import run_rows, stored_runs, upsert

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=72, help="trailing window to fill")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true",
                    help="fetch the newest complete run and report row counts; write nothing")
    args = ap.parse_args()

    load_dotenv(HERE / ".env")
    init_earth_engine()
    if args.check:
        return check()

    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=args.hours)
    runs = run_times(WN3_10KM, since, now)
    have = stored_runs(since)
    todo = runs[~runs["init"].isin(have)]
    newest = runs["init"].max() if len(runs) else None
    print(f"{len(runs)} runs in Earth Engine since {since:%Y-%m-%d %H:%M}Z, {len(have)} stored, "
          f"{len(todo)} to fetch; newest run {newest:%Y-%m-%d %H:%M}Z" if newest is not None
          else "no runs found", flush=True)
    if todo.empty:
        return 0

    pending, failed = [], []

    def one(init: pd.Timestamp):
        try:
            return fetch_run(init)
        except Incomplete:
            pending.append(init)
        except Exception as e:  # noqa: BLE001
            # Earth Engine errors describe the request, not the data.
            failed.append((init, str(e)[:200]))
        return None

    with ThreadPoolExecutor(args.workers) as pool:
        frames = [f for f in pool.map(one, todo["init"]) if f is not None]

    rows = run_rows(pd.concat(frames, ignore_index=True), todo) if frames else []
    if rows:
        upsert(rows)
    for r in rows:
        print(f"  stored {r['init_time']}  ({r['source']}, usable from {r['available_at']})")
    for init in sorted(pending):
        print(f"  waiting {init:%Y-%m-%d %H:%M}Z: not every hour is in Earth Engine yet")
    for init, err in failed:
        print(f"  FAILED {init:%Y-%m-%d %H:%M}Z: {err}")
    return 1 if failed else 0


def check() -> int:
    now = datetime.now(timezone.utc)
    runs = run_times(WN3_10KM, now - timedelta(hours=24), now)
    for init in sorted(runs["init"], reverse=True):
        try:
            frame = fetch_run(init)
        except Incomplete:
            continue
        print(f"OK: Earth Engine works with this credential. Newest complete run "
              f"{init:%Y-%m-%d %H:%M}Z, {len(frame)} rows fetched, nothing written.")
        return 0
    print(f"Earth Engine answered but no complete run in the last 24 h ({len(runs)} listed).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
