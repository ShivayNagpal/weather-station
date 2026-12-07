"""Write and query the satellite_frames table through PostgREST.

Writes need the service-role key: the table is world-readable (weather_features
reads it with the anon key) but has no write policy.
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timedelta

import requests

from .reduce import FEATURES, REDUCER_VERSION

TABLE = "satellite_frames"
COLUMNS = ("frame_time", "published_at", "source", "reducer_version", *FEATURES)
# Display-only raw pixels (see extract.ir_window); live frames only.
WINDOW = "ir_window"
WINDOW_RETENTION = timedelta(days=7)
BATCH = 500
TIMEOUT = 120


def _endpoint() -> tuple[str, dict]:
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set")
    headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    return f"{url.rstrip('/')}/rest/v1/{TABLE}", headers


def _clean(row: dict) -> dict:
    out = {}
    for c in COLUMNS:
        v = row.get(c)
        if isinstance(v, float) and math.isnan(v):
            v = None
        out[c] = v
    # Only sent when present: a backfill row without it must not wipe a stored one
    # (merge-duplicates overwrites every column in the payload).
    if WINDOW in row:
        out[WINDOW] = row[WINDOW]
    return out


def upsert(rows: list[dict]) -> int:
    """Insert or replace rows by frame_time. Idempotent; returns rows sent."""
    endpoint, headers = _endpoint()
    headers = {**headers, "Prefer": "resolution=merge-duplicates,return=minimal"}
    for i in range(0, len(rows), BATCH):
        batch = [_clean(r) for r in rows[i:i + BATCH]]
        bad = {r["reducer_version"] for r in batch} - {REDUCER_VERSION}
        if bad:
            raise RuntimeError(f"refusing to write reducer_version {bad}; current is {REDUCER_VERSION}")
        r = requests.post(endpoint, params={"on_conflict": "frame_time"}, json=batch,
                          headers=headers, timeout=TIMEOUT)
        if not r.ok:
            raise RuntimeError(f"upsert failed ({r.status_code}): {r.text[:500]}")
    return len(rows)


def stored_frames(since: datetime, until: datetime, with_window: bool = False) -> set[datetime]:
    """frame_times already stored at the current reducer version in [since, until).

    with_window counts a frame as stored only if it also has its ir_window, so the
    live ingest re-fetches recent frames that were loaded by a backfill.
    """
    endpoint, headers = _endpoint()
    extra = [(WINDOW, "not.is.null")] if with_window else []
    r = requests.get(endpoint, headers=headers, timeout=TIMEOUT, params=[
        ("select", "frame_time"),
        *extra,
        ("reducer_version", f"eq.{REDUCER_VERSION}"),
        ("frame_time", f"gte.{since.isoformat()}"),
        ("frame_time", f"lt.{until.isoformat()}"),
        ("limit", "5000"),
    ])
    r.raise_for_status()
    return {datetime.fromisoformat(x["frame_time"]) for x in r.json()}


def prune_windows(now: datetime) -> None:
    """Clear ir_window on frames older than WINDOW_RETENTION; features are kept."""
    endpoint, headers = _endpoint()
    r = requests.patch(endpoint, headers={**headers, "Prefer": "return=minimal"}, timeout=TIMEOUT,
                       params=[("frame_time", f"lt.{(now - WINDOW_RETENTION).isoformat()}"),
                               (WINDOW, "not.is.null")],
                       json={WINDOW: None})
    if not r.ok:
        raise RuntimeError(f"pruning ir_window failed ({r.status_code}): {r.text[:300]}")
