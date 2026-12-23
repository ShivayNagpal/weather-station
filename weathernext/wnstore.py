"""Write and read the weathernext_runs table through PostgREST.

One row per WeatherNext 3 run at the roof: when it was released, when the model
may use it, and 48 hourly values per variable as arrays (lead 1 h at index 1).
weather_features() in portfolio/supabase/migrations reads these rows; nothing
else does.

The table has row level security and no read policy, so only the service role
can see it. Google's terms restrict republishing WeatherNext data that is less
than an hour old, and anything the anon key can read is public. For the same
reason nothing here prints a forecast value: this repository and its Actions
logs are public.
"""

from __future__ import annotations

import math
import os
from datetime import datetime

import pandas as pd
import requests

TABLE = "weathernext_runs"
MAX_LEAD = 48

# Table column -> point-file column (see backfill.py for units). Order is the
# table's column order.
VARIABLES: dict[str, str] = {
    "temp": "temperature_2m_mean",
    "temp_p10": "temperature_2m_p10",
    "temp_p90": "temperature_2m_p90",
    "temp5": "station_head_temperature_2m_mean",
    "dew": "dewpoint_temperature_2m_mean",
    "cloud": "total_cloud_cover_mean",
    "sun": "surface_solar_radiation_downwards_1hr_mean",
    "rain": "total_precipitation_1hr_mean",
    "rain_p75": "total_precipitation_1hr_p75",
    "rain_p90": "total_precipitation_1hr_p90",
    "imerg": "imerg_tp_1hr_mean",
    "wind": "wind_speed_10m_mean",
    "mslp": "mean_sea_level_pressure_mean",
}

# When a run may be used. A run Earth Engine received within a day of its init
# was released live, and is usable PIPELINE_MARGIN after that (this job polls
# every 15 minutes and GitHub starts scheduled jobs late). Older history was
# backfilled by Google months later, so its real release time is unknown: it
# gets init + ARCHIVE_DELAY, the 95th percentile of measured live delays (see
# probe.py), plus the same margin. backtest.py uses these same rules.
LIVE_THRESHOLD = pd.Timedelta(hours=24)
ARCHIVE_DELAY = pd.Timedelta(hours=8.5)
PIPELINE_MARGIN = pd.Timedelta(minutes=45)

BATCH = 200
TIMEOUT = 120


def availability(init: pd.Series, ingested: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(source, available_at) for each run, by the rules above."""
    live = (ingested - init) < LIVE_THRESHOLD
    released = ingested.where(live, init + ARCHIVE_DELAY)
    return live.map({True: "live", False: "archive"}), released + PIPELINE_MARGIN


def run_rows(points: pd.DataFrame, runs: pd.DataFrame) -> list[dict]:
    """Table rows from a point frame (init, lead, variables) and run times.

    Only runs with every lead from 1 to MAX_LEAD are returned: weather_features
    indexes the arrays by lead, so a short array would shift every value.
    """
    runs = runs.drop_duplicates("init").set_index("init")
    source, available = availability(runs.index.to_series(), runs["ingested"])
    rows = []
    for init, g in points.groupby("init", sort=True):
        if init not in runs.index:
            continue
        g = g.sort_values("lead")
        if g["lead"].tolist() != list(range(1, MAX_LEAD + 1)):
            continue
        row = {
            "init_time": init.isoformat(),
            "ingested_at": runs.at[init, "ingested"].isoformat(),
            "available_at": available[init].isoformat(),
            "source": source[init],
        }
        for col, src in VARIABLES.items():
            row[col] = [None if (v is None or math.isnan(v)) else float(v)
                        for v in g[src].to_numpy(dtype="float64")]
        rows.append(row)
    return rows


def _endpoint() -> tuple[str, dict]:
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set")
    headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    return f"{url.rstrip('/')}/rest/v1/{TABLE}", headers


def upsert(rows: list[dict]) -> int:
    """Insert or replace rows by init_time. Idempotent; returns rows sent."""
    endpoint, headers = _endpoint()
    headers = {**headers, "Prefer": "resolution=merge-duplicates,return=minimal"}
    for i in range(0, len(rows), BATCH):
        r = requests.post(endpoint, params={"on_conflict": "init_time"}, json=rows[i:i + BATCH],
                          headers=headers, timeout=TIMEOUT)
        if not r.ok:
            # PostgREST errors name columns and constraints, never row values.
            raise RuntimeError(f"upsert failed ({r.status_code}): {r.text[:300]}")
    return len(rows)


def stored_runs(since: datetime) -> set[pd.Timestamp]:
    """init_times already stored from `since` on."""
    endpoint, headers = _endpoint()
    out: set[pd.Timestamp] = set()
    offset = 0
    while True:
        r = requests.get(endpoint, headers=headers, timeout=TIMEOUT, params=[
            ("select", "init_time"),
            ("init_time", f"gte.{since.isoformat()}"),
            ("order", "init_time"),
            ("limit", "1000"),
            ("offset", str(offset)),
        ])
        r.raise_for_status()
        page = r.json()
        out |= {pd.Timestamp(x["init_time"]).tz_convert("UTC") for x in page}
        if len(page) < 1000:
            return out
        offset += len(page)
