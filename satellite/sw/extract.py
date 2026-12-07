"""One frame in, one feature row out: the function backfill and live ingest share."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from .reduce import FEATURES, REDUCER_VERSION, VALID_RANGE_K, Footprint, footprint, reduce
from .source import (ARCHIVE_STORE, BANDS, GRID_DEG, IR, lat_of_row, live_published_at,
                     lon_of_col, read_rows, store_for)

# Archive frames carry no publication time. Training assumes this delay, which
# is also the availability rule weather_features() applies to every frame
# (live delays measured 21-35 min on 2026-12-05/06).
ASSUMED_DELAY = timedelta(minutes=45)


def read_window(frame_time: datetime, fp: Footprint) -> tuple[dict, int]:
    window, fetched = {}, 0
    for band in BANDS:
        rows, n = read_rows(frame_time, band, fp.rows_to_read)
        window[band] = rows[fp.rows, fp.cols]
        fetched += n
    return window, fetched


def ir_window(window: dict, fp: Footprint) -> dict:
    """The raw 11.2 um pixels around the station, for display (not a model input).

    Row 0 is the northernmost row, column 0 the westernmost; values are pixel-centre
    brightness temperatures in K rounded to 0.1, or None where invalid.
    """
    ir = window[IR]
    valid = np.isfinite(ir) & (ir >= VALID_RANGE_K[0]) & (ir <= VALID_RANGE_K[1])
    rows = [[round(float(v), 1) if ok else None for v, ok in zip(r, m)] for r, m in zip(ir, valid)]
    return {
        "lat0": round(lat_of_row(fp.row0), 4),
        "lon0": round(lon_of_col(fp.col0), 4),
        "step": GRID_DEG,
        "rows": ir.shape[0],
        "cols": ir.shape[1],
        "k": rows,
    }


def frame_row(frame_time: datetime, fp: Footprint | None = None,
              keep_window: bool = False) -> tuple[dict, int]:
    """The satellite_frames row for one frame, plus compressed bytes fetched.

    keep_window adds `ir_window` (the raw pixels, for the website). Only the live
    ingest sets it; backfill rows never carry it.

    Raises source.FrameMissing if any band is absent.
    """
    fp = fp or footprint()
    window, fetched = read_window(frame_time, fp)
    store, _ = store_for(frame_time)
    published = None if store == ARCHIVE_STORE else live_published_at(frame_time)
    row = {
        "frame_time": frame_time.astimezone(timezone.utc).isoformat(),
        "published_at": (published or frame_time + ASSUMED_DELAY).isoformat(),
        "source": "archive" if store == ARCHIVE_STORE else "live",
        "reducer_version": REDUCER_VERSION,
        **reduce(window, fp),
    }
    if keep_window:
        row["ir_window"] = ir_window(window, fp)
    assert set(FEATURES) <= row.keys()
    return row, fetched
