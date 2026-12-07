"""One frame in, one feature row out: the function backfill and live ingest share."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .reduce import FEATURES, REDUCER_VERSION, Footprint, footprint, reduce
from .source import BANDS, ARCHIVE_STORE, live_published_at, read_rows, store_for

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


def frame_row(frame_time: datetime, fp: Footprint | None = None) -> tuple[dict, int]:
    """The satellite_frames row for one frame, plus compressed bytes fetched.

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
    assert set(FEATURES) <= row.keys()
    return row, fetched
