#!/usr/bin/env python3
"""Live ingest: reduce any recent SatWeave frames not yet in satellite_frames.

Runs on a GitHub Actions cron twice an hour. Rather than "fetch the newest
frame", it fills every gap in a trailing window (default 48h), so a skipped or
delayed run -- routine for scheduled Actions -- heals itself on the next one.
Upserts make overlapping runs harmless.

Exit status is non-zero if any frame the bucket has could not be stored, so a
persistent failure shows up as a failed workflow run.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from sw.extract import frame_row
from sw.reduce import footprint
from sw.source import list_live_frames
from sw.store import prune_windows, stored_frames, upsert


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=48, help="trailing window to keep complete")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    since = (now - timedelta(hours=args.hours)).replace(minute=0, second=0, microsecond=0)

    available = [t for t in list_live_frames(after=since - timedelta(hours=1)) if t >= since]
    have = stored_frames(since, now + timedelta(hours=1), with_window=True)
    todo = [t for t in available if t not in have]
    newest = max(have | set(available), default=None)
    print(f"{len(available)} frames in bucket since {since:%Y-%m-%d %H:%M}Z, "
          f"{len(have)} stored, {len(todo)} to ingest; newest available "
          f"{newest:%Y-%m-%d %H:%M}Z" if newest else "no frames found", flush=True)
    if not todo:
        prune_windows(now)
        return 0

    fp = footprint()
    rows, failed = [], []

    def one(t):
        for attempt in range(3):
            try:
                return frame_row(t, fp, keep_window=True)[0]
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    failed.append((t, repr(e)))
                    return None
                time.sleep(5 * (attempt + 1))

    with ThreadPoolExecutor(args.workers) as pool:
        rows = [r for r in pool.map(one, todo) if r is not None]

    if rows:
        upsert(rows)
    prune_windows(now)
        for r in rows:
            print(f"  {r['frame_time']}  published {r['published_at']}  "
                  f"ir_min_50={r['ir_min_50']}  cold235_frac_100={r['cold235_frac_100']}")
    for t, err in failed:
        print(f"  FAILED {t:%Y-%m-%d %H:%M}: {err}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
