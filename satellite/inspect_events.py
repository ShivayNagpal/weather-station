#!/usr/bin/env python3
"""Sanity-check reduce() on real imagery: rainy hours vs dry hours.

Pulls the station's heaviest rain hours from Supabase, reduces the satellite
frame from one hour BEFORE each (what a 1h-ahead forecast would have seen), and
does the same for a matched set of dry hours. If the cold-cloud features do not
separate the two groups, they will not help the model either.

Usage:
    .venv/bin/python inspect_events.py [--events 12] [--since 2026-01-01]
"""

from __future__ import annotations

import argparse
import os
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from sw.extract import frame_row
from sw.reduce import footprint
from sw.source import FrameMissing

SHOW = ["ir_center", "ir_min_25", "ir_min_100", "cold235_frac_50", "cold235_frac_100",
        "wvir_diff_max_100", "split_mean_50", "valid_frac_100"]


def rain_by_hour(since: str) -> pd.Series:
    """Hourly tip counts from weather_data (UTC), including dry hours."""
    load_dotenv(Path(__file__).parent.parent / "modelling" / ".env")
    url, key = os.environ["SUPABASE_URL"].rstrip("/"), os.environ["SUPABASE_ANON_KEY"]
    headers = {"apikey": key, "Authorization": f"Bearer {key}"}
    frames, start = [], pd.Timestamp(since, tz="UTC")
    end = pd.Timestamp.now(tz="UTC")
    while start < end:
        stop = min(start + pd.Timedelta("7D"), end)
        r = requests.get(f"{url}/rest/v1/weather_data", headers=headers, timeout=60, params=[
            ("select", "time,rain_tips"),
            ("time", f"gte.{start.isoformat()}"), ("time", f"lt.{stop.isoformat()}"),
            ("order", "time"),
        ])
        r.raise_for_status()
        if r.json():
            frames.append(pd.DataFrame(r.json()))
        start = stop
    df = pd.concat(frames)
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    return df.set_index("time")["rain_tips"].fillna(0).resample("1h").sum(min_count=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=10)
    ap.add_argument("--since", default="2026-01-01")
    args = ap.parse_args()

    hourly = rain_by_hour(args.since)
    observed = hourly.dropna()
    print(f"{len(observed):,} observed hours, {int((observed > 0).sum())} with rain")

    # Heaviest rain hours, at most one per day so a single storm can't fill the list.
    wet = observed[observed > 0].sort_values(ascending=False)
    picked, days = [], set()
    for t, tips in wet.items():
        if t.date() not in days:
            picked.append(t)
            days.add(t.date())
        if len(picked) == args.events:
            break

    # Dry hours: no rain within +-6h, same months as the wet set.
    dry_pool = [t for t, v in observed.items()
                if v == 0 and t.month in {p.month for p in picked}
                and observed[t - pd.Timedelta("6h"):t + pd.Timedelta("6h")].sum() == 0]
    random.seed(0)
    dry = random.sample(dry_pool, min(args.events, len(dry_pool)))

    fp = footprint()
    rows, total = [], 0
    for label, hours in (("rain", picked), ("dry", dry)):
        for t in hours:
            frame = (t - timedelta(hours=1)).to_pydatetime().astimezone(timezone.utc)
            try:
                row, n = frame_row(frame, fp)
            except FrameMissing:
                print(f"  missing frame {frame:%Y-%m-%d %H:%M}")
                continue
            total += n
            rows.append({"group": label, "rain_hour": f"{t:%Y-%m-%d %H:%M}",
                         "tips": int(observed[t]), **{k: row[k] for k in SHOW}})

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(out.to_string(index=False))
    print("\nGroup medians:")
    print(out.groupby("group")[SHOW].median().round(3).to_string())
    print(f"\n{len(out)} frames, {total / 1e6:.0f} MB fetched "
          f"({total / max(len(out), 1) / 1e6:.1f} MB per frame for 4 bands)")


if __name__ == "__main__":
    main()
