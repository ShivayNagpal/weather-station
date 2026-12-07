#!/usr/bin/env python3
"""Backfill satellite feature rows to a local CSV. No imagery is kept.

Each frame is streamed, reduced to one row in memory, and discarded; the only
thing written is the CSV (~200 bytes per hour). Needs no credentials -- the
bucket is public and nothing is sent to Supabase. Loading the CSV into the
satellite_frames table is a separate, later step, taken only if the with/without
comparison says the features are worth having.

Resumable: frames already in the CSV at the current REDUCER_VERSION are skipped,
so an interrupted run just continues. Frames the bucket does not have are
recorded in <out>.missing and skipped next time (use --retry-missing to retry).

Usage:
    caffeinate -i .venv/bin/python backfill.py                       # 2025-10-26 .. now
    .venv/bin/python backfill.py --start 2026-07-01 --end 2026-07-02 # a sample
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sw.extract import frame_row
from sw.reduce import FEATURES, REDUCER_VERSION, footprint
from sw.source import FrameMissing

# First station reading is 2025-10-26; the 25h feature warmup means nothing
# earlier is ever used for training.
DEFAULT_START = "2025-10-25T00:00:00+00:00"
COLUMNS = ["frame_time", "published_at", "source", "reducer_version", *FEATURES]
RETRIES = 4


def hours(start: datetime, end: datetime) -> list[datetime]:
    t = start.replace(minute=0, second=0, microsecond=0)
    out = []
    while t < end:
        out.append(t)
        t += timedelta(hours=1)
    return out


def parse(s: str) -> datetime:
    t = datetime.fromisoformat(s)
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def already_done(out: Path) -> set[str]:
    if not out.exists():
        return set()
    with out.open() as f:
        return {r["frame_time"] for r in csv.DictReader(f)
                if int(r["reducer_version"]) == REDUCER_VERSION}


def fetch(frame: datetime, fp):
    """frame_row with retries for transient network errors; FrameMissing is final."""
    for attempt in range(RETRIES):
        try:
            return frame_row(frame, fp)
        except FrameMissing:
            raise
        except Exception:
            if attempt == RETRIES - 1:
                raise
            time.sleep(2 ** attempt * 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=None, help="exclusive; default: the current hour")
    ap.add_argument("--out", default=str(Path(__file__).parent / "data" / "satellite_frames.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retry-missing", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    missing_log = out.with_suffix(".missing")
    end = parse(args.end) if args.end else datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    done = already_done(out)
    known_missing = set() if args.retry_missing or not missing_log.exists() \
        else set(missing_log.read_text().split())
    todo = [t for t in hours(parse(args.start), end)
            if t.isoformat() not in done and t.isoformat() not in known_missing]
    print(f"{len(done):,} frames already in {out.name}; {len(todo):,} to fetch "
          f"with {args.workers} workers (reducer v{REDUCER_VERSION})", flush=True)
    if not todo:
        return 0

    fp = footprint()
    new_file = not out.exists() or out.stat().st_size == 0
    started, fetched, n_ok, n_missing, failures = time.time(), 0, 0, 0, []

    with out.open("a", newline="") as f, missing_log.open("a") as mf, \
            ThreadPoolExecutor(args.workers) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        futures = {pool.submit(fetch, t, fp): t for t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            try:
                row, n = fut.result()
                writer.writerow(row)
                f.flush()
                fetched += n
                n_ok += 1
            except FrameMissing:
                mf.write(t.isoformat() + "\n")
                mf.flush()
                n_missing += 1
            except Exception as e:  # noqa: BLE001 -- keep going, report at the end
                failures.append((t, repr(e)))

            if i % 25 == 0 or i == len(todo):
                el = time.time() - started
                eta = el / i * (len(todo) - i)
                print(f"  {i:>6,}/{len(todo):,}  {fetched / 1e9:6.1f} GB  "
                      f"{fetched / 1e6 / el:5.1f} MB/s  missing {n_missing}  failed {len(failures)}  "
                      f"eta {eta / 3600:4.1f} h", flush=True)

    print(f"\nwrote {n_ok:,} rows, {n_missing:,} missing, {len(failures)} failed, "
          f"{fetched / 1e9:.1f} GB in {(time.time() - started) / 60:.0f} min")
    for t, err in failures[:10]:
        print(f"  FAILED {t:%Y-%m-%d %H:%M}: {err}")
    if failures:
        print("Re-run to retry failed frames (they were not recorded as done).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
