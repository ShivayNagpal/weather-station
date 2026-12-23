#!/usr/bin/env python3
"""Stage 2: copy every WeatherNext 3 run since the station's first reading, at the
roof only, to local parquet files. Read-only against Earth Engine.

Output (git-ignored, never uploaded):
    data/runs.parquet             one row per run: init, ingested, delay_h
    data/wn3_point_YYYY-MM.parquet one row per run x hour ahead (1..48)

Each point file has init, valid and lead (hours), then every 10 km band except
sea surface temperature (empty over land) and every 5 km band, converted and
rounded to what a forecast can use:

    temperature, dew point   K    -> degC, 0.01
    precipitation (1 h)      m    -> mm, 0.001
    cloud cover              0..1 -> %, 0.1
    solar radiation (1 h)    J/m2 -> mean W/m2 over the hour, 0.1
    pressure                 Pa   -> hPa, 0.01
    wind                     m/s, 0.01

Raw values carry noise-level decimals that defeat compression; this rounding
loses nothing a forecast could use.

Months already on disk are skipped, so an interrupted run resumes. The current
month is always refetched, since its runs are still arriving. A month is written
only when every run in it was fetched.

Usage:
    python backfill.py [--workers 8] [--since 2025-10-26] [--only 2025-10]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import ee
import pandas as pd
from dotenv import load_dotenv

from probe import STATION_LAT, STATION_LON, STATION_START, WN3_5KM, WN3_10KM, run_times

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MAX_LEAD = 48  # hourly runs stop here; the 15-day runs are cut to match
RETRIES = 6
SCOPES = ["https://www.googleapis.com/auth/earthengine",
          "https://www.googleapis.com/auth/cloud-platform"]


class Incomplete(RuntimeError):
    """A run Earth Engine does not hold every hour of yet, on one grid or both."""


def init_earth_engine() -> None:
    """Application default credentials: your gcloud login locally, the service
    account from google-github-actions/auth in CI."""
    import google.auth

    creds, _ = google.auth.default(scopes=SCOPES)
    ee.Initialize(creds, project=os.environ["EE_PROJECT"])


def convert(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c in ("init", "valid", "lead"):
            continue
        v = out[c].astype("float64")
        if "temperature" in c:
            v = (v - 273.15).round(2)
        elif "_tp_1hr" in c or c.startswith("total_precipitation"):
            v = (v * 1000).round(3)
        elif "cloud_cover" in c:
            v = (v * 100).round(1)
        elif "radiation" in c:
            v = (v / 3600).round(1)
        elif "pressure" in c:
            v = (v / 100).round(2)
        else:  # wind
            v = v.round(2)
        out[c] = v.astype("float32")
    return out


def region(asset: str, init: str, scale: float) -> pd.DataFrame:
    col = (
        ee.ImageCollection(asset)
        .filter(ee.Filter.eq("start_time", init))
        .filter(ee.Filter.lte("forecast_hour", MAX_LEAD))
    )
    table = col.getRegion(ee.Geometry.Point([STATION_LON, STATION_LAT]), scale).getInfo()
    return pd.DataFrame(table[1:], columns=table[0]).drop(columns=["longitude", "latitude", "time"])


def fetch_run(init: pd.Timestamp) -> pd.DataFrame:
    """Both grids for one run, merged on image id, with retries on quota errors."""
    key = init.strftime("%Y-%m-%dT%H:%M:%SZ")
    for attempt in range(RETRIES):
        try:
            a = region(WN3_10KM, key, 10000)
            b = region(WN3_5KM, key, 5000)
            break
        except ee.EEException as e:
            if attempt == RETRIES - 1:
                raise RuntimeError(f"{key}: {e}") from e
            time.sleep(min(60, 2 ** attempt * 3))
    if len(a) != MAX_LEAD or len(b) != MAX_LEAD:
        raise Incomplete(f"{key}: {len(a)} hours on the 10 km grid, {len(b)} on 5 km")
    df = a.merge(b, on="id", how="outer")
    df = df[[c for c in df.columns if not c.startswith("sea_surface")]]
    ids = df.pop("id").str.split("_", expand=True)
    df.insert(0, "init", pd.to_datetime(ids[0], format="%Y%m%d%H%M", utc=True))
    df.insert(1, "valid", pd.to_datetime(ids[1], format="%Y%m%d%H%M", utc=True))
    df.insert(2, "lead", ((df["valid"] - df["init"]).dt.total_seconds() // 3600).astype("int16"))
    if len(df) != MAX_LEAD:
        raise RuntimeError(f"{key}: expected {MAX_LEAD} hours, got {len(df)}")
    return convert(df)


def month_file(period: pd.Period) -> Path:
    return DATA / f"wn3_point_{period}.parquet"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--since", default=STATION_START.strftime("%Y-%m-%d"))
    ap.add_argument("--only", help="a single month, e.g. 2025-10")
    args = ap.parse_args()

    load_dotenv(HERE / ".env")
    init_earth_engine()
    DATA.mkdir(exist_ok=True)

    now = datetime.now(timezone.utc)
    since = pd.Timestamp(args.since, tz="UTC").to_pydatetime()
    print(f"Listing runs since {since:%Y-%m-%d} ...", flush=True)
    runs = run_times(WN3_10KM, since, now)
    runs.to_parquet(DATA / "runs.parquet", index=False)
    print(f"  {len(runs):,} runs; saved data/runs.parquet", flush=True)

    this_month = pd.Timestamp(now).to_period("M")
    months = runs["init"].dt.tz_convert(None).dt.to_period("M")
    failed = 0
    start = time.time()
    done_runs = 0
    total_runs = len(runs)

    for period, group in runs.groupby(months):
        if args.only and str(period) != args.only:
            total_runs -= len(group)
            continue
        out = month_file(period)
        if out.exists() and period != this_month:
            print(f"{period}: already on disk, skipping", flush=True)
            total_runs -= len(group)
            continue

        frames, errors = [], []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(fetch_run, i): i for i in group["init"]}
            for n, fut in enumerate(as_completed(futures), 1):
                try:
                    frames.append(fut.result())
                except Exception as e:  # keep going; the month is not written
                    errors.append(str(e)[:200])
                done_runs += 1
                if n % 50 == 0 or n == len(futures):
                    rate = done_runs / (time.time() - start)
                    left = (total_runs - done_runs) / rate / 60 if rate else float("nan")
                    print(f"  {period}: {n}/{len(futures)} runs  "
                          f"(overall {done_runs}/{total_runs}, ~{left:.0f} min left)", flush=True)

        if errors:
            failed += 1
            print(f"{period}: {len(errors)} runs failed, month NOT written. First: {errors[0]}",
                  flush=True)
            continue
        df = pd.concat(frames, ignore_index=True).sort_values(["init", "lead"])
        df.to_parquet(out, index=False, compression="zstd")
        print(f"{period}: {len(df):,} rows, {out.stat().st_size / 1e6:.1f} MB, "
              f"{time.time() - t0:.0f}s", flush=True)

    total = sum(f.stat().st_size for f in DATA.glob("wn3_point_*.parquet"))
    print(f"\nDone in {(time.time() - start) / 60:.0f} min. "
          f"{len(list(DATA.glob('wn3_point_*.parquet')))} month files, {total / 1e6:.0f} MB. "
          f"{failed} months failed (rerun to retry them).", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
