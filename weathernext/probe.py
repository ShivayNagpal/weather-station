#!/usr/bin/env python3
"""Stage 1 probe: is WeatherNext 3 usable as a forecast input for the station?

Read-only. Answers four questions before anything is backfilled or built:

  1. What variables does each dataset carry?
  2. Is the history complete back to the station's first reading?
  3. How long after a run starts can we actually use it? (the leakage rule)
  4. How close is it to what the rooftop measures?

Nothing is written anywhere. Raw WeatherNext values stay on this machine: real-time
data is under Google's terms of use, which restrict republishing it.

Usage:
    pip install -r requirements.txt
    cp .env.example .env      # set EE_PROJECT
    python probe.py [--days 14]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import ee
import pandas as pd
import requests
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent

# Must match satellite/sw/reduce.py. Not imported from there because that pulls
# in the satellite package's own dependencies.
STATION_LAT = 29.3922
STATION_LON = 79.4522

ASSETS = "projects/gcp-public-data-weathernext/assets/"
WN3_10KM = ASSETS + "weathernext_3_0_0_0p1deg"
WN3_5KM = ASSETS + "weathernext_3_0_0_0p05deg"
WN2 = ASSETS + "weathernext_2_0_0"

# First station reading. History before this is useless to us.
STATION_START = datetime(2025, 10, 26, tzinfo=timezone.utc)

# Runs at these hours go out 15 days; the hourly runs in between only 48h.
MAIN_RUN_HOURS = (0, 6, 12, 18)

# A run counts as released live if it reached Earth Engine within this long.
# Backfilled history was ingested months later, so its timestamps say nothing
# about when a forecast would really have been available.
LIVE_THRESHOLD_H = 24

IST = ZoneInfo("Asia/Kolkata")


def utc(ms: float) -> datetime:
    return datetime.fromtimestamp(ms / 1000, timezone.utc)


def header(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


# --------------------------------------------------------------------------- 1


def variables() -> None:
    header("1. VARIABLES")
    for name, asset in [("WN3 10 km", WN3_10KM), ("WN3 5 km", WN3_5KM)]:
        img = ee.Image(ee.ImageCollection(asset).filterDate("2026-12-01", "2026-12-02").first())
        bands = img.bandNames().getInfo()
        stats = sorted({b.rsplit("_", 1)[1] for b in bands})
        base = sorted({b.rsplit("_", 1)[0] for b in bands})
        print(f"\n  {name}: {len(base)} variables x {len(stats)} statistics ({', '.join(stats)})")
        for v in base:
            print(f"    {v}")
    print("\n  WN2: 0.25 deg, 6-hourly, 64 separate member images (not used further here)")


# --------------------------------------------------------------------------- 2


def run_times(asset: str, start: datetime, end: datetime) -> pd.DataFrame:
    """One row per run: init time and when it reached Earth Engine.

    Uses the lead-1h image as the run's marker; every run has exactly one.
    Fetched a month at a time to keep each request small.
    """
    rows = []
    cursor = start
    while cursor < end:
        nxt = min((cursor.replace(day=1) + timedelta(days=32)).replace(day=1), end)
        lst = (
            ee.ImageCollection(asset)
            .filterDate(cursor.isoformat(), nxt.isoformat())
            .filter(ee.Filter.eq("forecast_hour", 1))
            .reduceColumns(ee.Reducer.toList(2), ["system:time_start", "ingestion_time_utc"])
            .get("list")
            .getInfo()
        )
        rows += lst
        cursor = nxt
    df = pd.DataFrame(rows, columns=["init_ms", "ingested_s"])
    df["init"] = pd.to_datetime(df["init_ms"], unit="ms", utc=True)
    df["ingested"] = pd.to_datetime(df["ingested_s"], unit="s", utc=True)
    df["delay_h"] = (df["ingested"] - df["init"]).dt.total_seconds() / 3600
    return df.drop(columns=["init_ms", "ingested_s"]).sort_values("init").reset_index(drop=True)


def coverage(runs: dict[str, pd.DataFrame], end: datetime) -> None:
    header(f"2. COVERAGE since {STATION_START:%Y-%m-%d}")
    for name, df in runs.items():
        df = df[df["init"] < pd.Timestamp(end).floor("D")]  # today is still arriving
        per_day = df.groupby(df["init"].dt.floor("D")).size()
        all_days = pd.date_range(STATION_START, pd.Timestamp(end).floor("D"), freq="D",
                                 inclusive="left", tz="UTC")
        per_day = per_day.reindex(all_days, fill_value=0)

        # Run cadence changed from 8 to 24 a day; flag days below the usual count
        # for their own month rather than against a fixed number.
        month = per_day.index.to_period("M")
        usual = per_day.groupby(month).transform(lambda s: s.mode().max())
        short = per_day[per_day < usual]

        print(f"\n  {name}: {len(df):,} runs over {len(per_day)} days")
        by_month = per_day.groupby(month).agg(["sum", "min", "max"])
        for m, r in by_month.iterrows():
            print(f"    {m}  {r['sum']:>4} runs  ({r['min']}-{r['max']} a day)")
        if short.empty:
            print("    no short days")
        else:
            print(f"    {len(short)} days below their month's usual count:")
            for day, n in short.items():
                print(f"      {day:%Y-%m-%d}  {n} runs (usual {usual[day]})")


# --------------------------------------------------------------------------- 3


def release_delay(df: pd.DataFrame) -> None:
    header("3. RELEASE DELAY (WN3 10 km)")
    live = df[df["delay_h"] < LIVE_THRESHOLD_H]
    back = df[df["delay_h"] >= LIVE_THRESHOLD_H]
    if live.empty:
        print("  no live-released runs found")
        return
    first_live = live["init"].min()
    print(f"  backfilled (ingested >= {LIVE_THRESHOLD_H}h after init): {len(back):,} runs, "
          f"latest {back['init'].max():%Y-%m-%d %H:%M}Z" if not back.empty else "  no backfilled runs")
    print(f"  released live: {len(live):,} runs, first {first_live:%Y-%m-%d %H:%M}Z")
    late_after = back[back["init"] > first_live]
    if not late_after.empty:
        print(f"  {len(late_after)} runs after that date still arrived >= {LIVE_THRESHOLD_H}h late")

    live = live.assign(kind=live["init"].dt.hour.isin(MAIN_RUN_HOURS).map(
        {True: "main (00/06/12/18Z, 15 days)", False: "hourly (48h)"}))
    print("\n  delay after init, live runs only (hours):")
    print(f"    {'run type':<30} {'n':>5} {'p50':>6} {'p90':>6} {'p95':>6} {'p99':>6} {'max':>6}")
    for kind, g in live.groupby("kind"):
        q = g["delay_h"].quantile([0.5, 0.9, 0.95, 0.99])
        print(f"    {kind:<30} {len(g):>5} {q[0.5]:>6.1f} {q[0.9]:>6.1f} {q[0.95]:>6.1f} {q[0.99]:>6.1f} "
              f"{g['delay_h'].max():>6.1f}")
    for pct in (0.95, 0.99):
        rule = math.ceil(live["delay_h"].quantile(pct) * 2) / 2
        print(f"\n  Usable from init + {rule:g}h covers {pct:.0%} of live releases."
              if pct == 0.95 else f"  Usable from init + {rule:g}h covers {pct:.0%}.")
    print("  A release later than the rule means the backtest would use a run that, live, was")
    print("  not out yet; the stricter rule avoids that at the cost of staler runs.")
    print("  Forecasts from runs before the live start were made after the fact. If those dates")
    print("  overlap WN3's training data they will look better than a real forecast would have;")
    print(f"  score the period from {first_live:%Y-%m-%d} onward separately.")


# --------------------------------------------------------------------------- 4


def station_readings(since: datetime, until: datetime) -> pd.DataFrame:
    url = os.environ["SUPABASE_URL"].rstrip("/")
    key = os.environ["SUPABASE_ANON_KEY"]
    headers = {"apikey": key, "Authorization": f"Bearer {key}"}
    frames, cursor = [], since
    while cursor < until:
        nxt = min(cursor + timedelta(days=7), until)  # 2016 rows, under the 2500 cap
        r = requests.get(
            f"{url}/rest/v1/weather_data",
            headers=headers,
            params=[("select", "time,temperature,humidity"),
                    ("time", f"gte.{cursor.isoformat()}"), ("time", f"lt.{nxt.isoformat()}"),
                    ("order", "time")],
            timeout=60,
        )
        r.raise_for_status()
        frames.append(pd.DataFrame(r.json()))
        cursor = nxt
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    df = df[df["temperature"].between(-30, 50)]  # same guard as the SQL views
    a, b = 17.62, 243.12  # Magnus
    gamma = a * df["temperature"] / (b + df["temperature"]) + (df["humidity"].clip(1, 100) / 100).map(math.log)
    df["dewpoint"] = b * gamma / (a - gamma)
    return df.sort_values("time").reset_index(drop=True)


def point_series(asset: str, bands: list[str], since: datetime, until: datetime,
                 max_lead: int, scale: float) -> pd.DataFrame:
    """Values at the station for every main run in [since, until), leads 1..max_lead.

    One request per day of runs: a fortnight in one go exceeds Earth Engine's
    per-request memory on the 10 km collection.
    """
    hours = ee.Filter.Or(*[ee.Filter.calendarRange(h, h, "hour") for h in MAIN_RUN_HOURS])
    point = ee.Geometry.Point([STATION_LON, STATION_LAT])
    frames, cursor = [], since
    while cursor < until:
        nxt = min(cursor + timedelta(days=1), until)
        col = (
            ee.ImageCollection(asset)
            .filterDate(cursor.isoformat(), nxt.isoformat())
            .filter(hours)
            .filter(ee.Filter.lte("forecast_hour", max_lead))
            .select(bands)
        )
        table = col.getRegion(point, scale).getInfo()
        if len(table) > 1:
            frames.append(pd.DataFrame(table[1:], columns=table[0]))
        cursor = nxt
    df = pd.concat(frames, ignore_index=True)
    ids = df["id"].str.split("_", expand=True)
    df["init"] = pd.to_datetime(ids[0], format="%Y%m%d%H%M", utc=True)
    df["valid"] = pd.to_datetime(ids[1], format="%Y%m%d%H%M", utc=True)
    df["lead"] = ((df["valid"] - df["init"]).dt.total_seconds() // 3600).astype(int)
    for b in bands:
        df[b] = df[b].astype(float) - 273.15  # K -> degC
    return df


def match_to_station(fc: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    """Pair each forecast with the reading nearest its valid time (within 5 min)."""
    fc = fc.sort_values("valid")
    merged = pd.merge_asof(fc, obs.rename(columns={"time": "valid"}), on="valid",
                           direction="nearest", tolerance=pd.Timedelta("5min"))
    return merged.dropna(subset=["temperature"])


def skill_table(df: pd.DataFrame, pairs: list[tuple[str, str, str]]) -> None:
    buckets = [(1, 6), (7, 12), (13, 24), (25, 48)]
    print(f"    {'':<28}" + "".join(f"{f'+{a}-{b}h':>16}" for a, b in buckets))
    print(f"    {'':<28}" + "".join(f"{'bias / MAE':>16}" for _ in buckets))
    for label, col, truth in pairs:
        cells = []
        for a, b in buckets:
            g = df[df["lead"].between(a, b)].dropna(subset=[col])
            if g.empty:
                cells.append(f"{'n/a':>16}")
                continue
            err = g[col] - g[truth]
            cells.append(f"{err.mean():>+7.1f} / {err.abs().mean():>4.1f}  ")
        print(f"    {label:<28}" + "".join(f"{c:>16}" for c in cells))


def versus_station(days: int, now: datetime) -> None:
    header(f"4. AGAINST THE ROOFTOP, last {days} days (main runs, leads 1-48h)")
    until = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    since = until - timedelta(days=days)

    obs = station_readings(since, until + timedelta(days=2))
    if obs.empty:
        print("  no station readings in this window; skipping")
        return
    print(f"  {len(obs):,} station readings, {obs['time'].min():%Y-%m-%d} .. {obs['time'].max():%Y-%m-%d}")

    fine = point_series(WN3_5KM, ["station_head_temperature_2m_mean",
                                  "station_head_dewpoint_temperature_2m_mean"],
                        since, until, 48, 5000)
    grid = point_series(WN3_10KM, ["temperature_2m_mean", "dewpoint_temperature_2m_mean"],
                        since, until, 48, 10000)
    fc = fine.merge(grid[["init", "valid", "lead", "temperature_2m_mean",
                          "dewpoint_temperature_2m_mean"]], on=["init", "valid", "lead"], how="outer")
    for name, d in [("5 km", fine), ("10 km", grid)]:
        print(f"  {name} grid cell centre: {d['latitude'].iloc[0]:.3f}, {d['longitude'].iloc[0]:.3f} "
              f"(station {STATION_LAT:.3f}, {STATION_LON:.3f})")

    m = match_to_station(fc, obs)
    print(f"  {m['init'].nunique()} runs, {len(m):,} forecast hours matched to a reading\n")
    print("  error = forecast - station, degC (bias: + means forecast too warm/moist)")
    skill_table(m, [
        ("temperature, 5 km", "station_head_temperature_2m_mean", "temperature"),
        ("temperature, 10 km", "temperature_2m_mean", "temperature"),
        ("dew point, 5 km", "station_head_dewpoint_temperature_2m_mean", "dewpoint"),
        ("dew point, 10 km", "dewpoint_temperature_2m_mean", "dewpoint"),
    ])

    # A steady offset is harmless (the model learns it); one that swings with the
    # time of day tells us the grid cell sees different terrain or sun than the roof.
    m["ist_hour"] = m["valid"].dt.tz_convert(IST).dt.hour
    err = m["station_head_temperature_2m_mean"] - m["temperature"]
    by_hour = err.groupby((m["ist_hour"] // 3) * 3).agg(["mean", "count"])
    print("\n  5 km temperature bias by station hour (IST):")
    print("    " + "  ".join(f"{h:02d}-{h + 2:02d}h {r['mean']:+.1f}" for h, r in by_hour.iterrows()))


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14, help="window for the rooftop comparison")
    args = ap.parse_args()

    load_dotenv(HERE / ".env")
    load_dotenv(HERE.parent / "modelling" / ".env")  # Supabase read key, if not set here
    project = os.environ.get("EE_PROJECT")
    if not project:
        print("EE_PROJECT is not set (see .env.example)", file=sys.stderr)
        return 1
    ee.Initialize(project=project)

    now = datetime.now(timezone.utc)
    print(f"Station {STATION_LAT}, {STATION_LON}; Earth Engine project {project}; {now:%Y-%m-%d %H:%M}Z")

    variables()
    runs = {name: run_times(asset, STATION_START, now)
            for name, asset in [("WN3 10 km", WN3_10KM), ("WN3 5 km", WN3_5KM)]}
    coverage(runs, now)
    release_delay(runs["WN3 10 km"])
    versus_station(args.days, now)
    return 0


if __name__ == "__main__":
    sys.exit(main())
