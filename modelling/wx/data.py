"""Fetch derived features from Supabase.

All feature engineering lives in the `weather_features(since)` SQL function, so
there is deliberately no feature computation here. If you find yourself wanting
to add a `df["something_new"] = ...` line in this file, add it to the SQL view
instead -- otherwise the Edge Function that serves predictions will not have it,
and the model will be fitted on inputs that inference cannot reproduce.
"""

from __future__ import annotations

import os

import pandas as pd
import requests

# Satellite features, kept as their own list so training can blank them (see
# satellite_dropout in wx/models.py). Defined by the satellite_frames migration
# in portfolio/supabase/migrations, computed by weather-station/satellite.
SATELLITE_COLUMNS: list[str] = [
    "sat_age_min",
    "sat_ir_center",
    "sat_ir_min_25",
    "sat_ir_min_50",
    "sat_ir_min_100",
    "sat_ir_mean_50",
    "sat_cold235_frac_50",
    "sat_cold235_frac_100",
    "sat_cold220_frac_100",
    "sat_wv62_mean_50",
    "sat_wv73_mean_50",
    "sat_split_mean_50",
    "sat_wvir_diff_max_100",
    "sat_ir_min_50_delta_1h",
    "sat_ir_min_50_delta_3h",
    "sat_cold235_frac_100_delta_1h",
    "sat_wvir_diff_max_100_delta_1h",
]

# The feature contract. Order matters: it is what gets baked into the exported
# model artifact and asserted by the Edge Function before scoring. Adding,
# removing or reordering anything here requires a retrain.
FEATURE_COLUMNS: list[str] = [
    # current conditions
    "temperature",
    "humidity",
    "pressure",
    "pm_25",
    "pm_10",
    "dewpoint",
    "dewpoint_depression",
    # temperature history
    "temp_1h_ago",
    "temp_3h_ago",
    "temp_24h_ago",
    "temp_delta_1h",
    "temp_delta_3h",
    "temp_mean_1h",
    "temp_min_24h",
    "temp_max_24h",
    # pressure tendency and variability
    "pressure_delta_1h",
    "pressure_delta_3h",
    "pressure_delta_6h",
    "pressure_delta_12h",
    "pressure_delta_24h",
    "pressure_std_3h",
    "pressure_std_6h",
    # humidity
    "humidity_mean_1h",
    "humidity_mean_3h",
    "humidity_mean_6h",
    "humidity_delta_1h",
    "humidity_delta_3h",
    # rain
    "rain_mm_now",
    "rain_mm_10m",
    "rain_mm_30m",
    "rain_mm_1h",
    "rain_mm_3h",
    "rain_mm_6h",
    "rain_mm_24h",
    # particulates
    "pm_25_mean_1h",
    "pm_25_mean_6h",
    "pm_10_mean_1h",
    # cyclical time
    "tod_sin",
    "tod_cos",
    "doy_sin",
    "doy_cos",
    # window completeness
    "obs_count_6h",
    # SatWeave satellite (satellite_frames, joined in weather_features). All NULL
    # when no frame is 45 min - 3h old; see SATELLITE_COLUMNS below.
    *SATELLITE_COLUMNS,
]

# WeatherNext 3 at the roof (weathernext_runs, joined in weather_features). All
# NULL when no run under 48 h old is usable; see WEATHERNEXT_DROPOUT in
# wx/models.py. Raw WeatherNext values are recoverable from these, which is why
# weather_features() is service-role only.
WEATHERNEXT_HORIZONS_H: tuple[int, ...] = (1, 2, 3, 6, 12, 24)
WEATHERNEXT_COMMON: list[str] = [
    "wn_run_age_h",
    "wn_temp_gap_now",
    "wn_temp5_gap_now",
    "wn_dew_gap_now",
    "wn_cloud_now",
    "wn_rain_3h_mean",
    "wn_rain_3h_p75",
    "wn_rain_3h_p90",
    "wn_imerg_3h_mean",
]


def weathernext_horizon_columns(h: int) -> list[str]:
    """The run's view of the next h hours, for the +h model."""
    if h not in WEATHERNEXT_HORIZONS_H:
        raise ValueError(f"weather_features has no WeatherNext columns for +{h}h")
    return [f"wn_temp_change_{h}", f"wn_temp5_change_{h}", f"wn_dew_change_{h}",
            f"wn_cloud_change_{h}", f"wn_sun_next_{h}", f"wn_spread_{h}",
            f"wn_wind_{h}", f"wn_mslp_change_{h}"]


WEATHERNEXT_COLUMNS: list[str] = WEATHERNEXT_COMMON + [
    c for h in WEATHERNEXT_HORIZONS_H for c in weathernext_horizon_columns(h)
]

# Everything the artifact's models may read, in the order of the feature contract.
# Each target then names its own subset (target_features), so the +1h model never
# sees the +24h columns and the rain model sees no WeatherNext at all: in the
# backtest WeatherNext made rain slightly worse on the live period.
CONTRACT_COLUMNS: list[str] = FEATURE_COLUMNS + WEATHERNEXT_COLUMNS


def temperature_features(h: int) -> list[str]:
    return FEATURE_COLUMNS + WEATHERNEXT_COMMON + weathernext_horizon_columns(h)


RAIN_FEATURES: list[str] = FEATURE_COLUMNS

# First reading is 2025-10-26. Starting earlier just wastes empty requests.
HISTORY_START = "2025-10-01T00:00:00Z"

# The widest window in the SQL function is 24h. Anything shorter than this
# silently returns truncated 12h/24h features rather than erroring.
MIN_WARMUP = pd.Timedelta("25h")


def _credentials() -> tuple[str, str]:
    # Service role: weather_features() is not callable with the anon key, since
    # its wn_* columns carry WeatherNext values (see the weathernext migration).
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set (see .env.example)"
        )
    return url.rstrip("/"), key


# PostgREST caps rows per response (2500 on this project). A chunk must stay
# comfortably under it: 7 days at 5-minute cadence is at most 2016 rows.
CHUNK = pd.Timedelta("7D")
ROW_CAP = 2500


def fetch_features(since: str, until: str | None = None) -> pd.DataFrame:
    """Return derived features from `since` onward, oldest first.

    Fetches bounded time chunks rather than paging with Range/OFFSET. Offsetting
    does not work here: the window functions are recomputed over the whole slice
    on every request and the offset grows, so deep pages eventually time out.

    Each chunk is requested with a CHUNK_OVERLAP head start and those leading rows
    are then discarded, so every row returned has full-depth rolling windows.
    Chunking without that overlap would silently restart all windows at each
    boundary -- the same truncation bug, repeated 39 times through the history.
    """
    url, key = _credentials()
    endpoint = f"{url}/rest/v1/rpc/weather_features"
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    start = pd.Timestamp(since).tz_convert("UTC") if pd.Timestamp(since).tzinfo \
        else pd.Timestamp(since, tz="UTC")
    end = pd.Timestamp(until, tz="UTC") if until else pd.Timestamp.now(tz="UTC")

    frames: list[pd.DataFrame] = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + CHUNK, end)

        response = requests.post(
            endpoint,
            headers=headers,
            json={
                # Reach back before the chunk so the widest window is filled...
                "since": (chunk_start - MIN_WARMUP).isoformat(),
                "until": chunk_end.isoformat(),
            },
            timeout=120,
        )
        response.raise_for_status()
        batch = response.json()

        if len(batch) >= ROW_CAP:
            raise RuntimeError(
                f"chunk {chunk_start:%Y-%m-%d} hit the {ROW_CAP}-row response cap; "
                "reduce CHUNK or rows are being silently dropped"
            )

        if batch:
            frame = pd.DataFrame(batch)
            frame["feature_time"] = pd.to_datetime(frame["feature_time"], utc=True)
            # ...then drop the warmup rows, keeping only this chunk's own span.
            frames.append(frame[frame["feature_time"] >= chunk_start])

        print(f"    {chunk_start:%Y-%m-%d}  +{len(frames[-1]) if frames else 0:>5,} rows",
              flush=True)
        chunk_start = chunk_end

    if not frames:
        raise RuntimeError(f"weather_features({since!r}) returned no rows")

    df = pd.concat(frames, ignore_index=True)
    df["feature_time"] = pd.to_datetime(df["feature_time"], utc=True)
    df = df.sort_values("feature_time").reset_index(drop=True)

    missing = set(CONTRACT_COLUMNS) - set(df.columns)
    if missing:
        raise RuntimeError(
            f"feature contract mismatch -- SQL function is missing: {sorted(missing)}"
        )
    return df


def drop_warmup(df: pd.DataFrame) -> pd.DataFrame:
    """Discard the leading rows whose rolling windows are truncated."""
    cutoff = df["feature_time"].min() + MIN_WARMUP
    return df[df["feature_time"] >= cutoff].reset_index(drop=True)
