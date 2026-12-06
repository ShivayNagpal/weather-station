"""Read SatWeave frames straight from the public bucket, a few rows at a time.

SatWeave stores every band of every time step as ONE whole-globe chunk
(1801 x 3600 float32, zstd), ~15 MB compressed. A zarr client would download all
of it to read the ~20 x 23 pixels around the station.

Two properties of the format let us do much better, and both are asserted at
runtime rather than assumed:

  * The only codecs are `bytes` (little-endian) and `zstd` -- no shuffle, no
    transpose -- so the decompressed stream is the array in C order.
  * Latitude runs from +90 down to -90, so the rows we need sit near the START
    of the stream.

So we stream-decompress the chunk and hang up once the station's rows have been
decoded. At 29.4 N that is ~36% of the download. If the bucket ever changes
either property, `check_band` raises instead of returning the wrong rows.

No credentials: the bucket is public and is read over plain HTTPS.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
import requests
import zstandard

BUCKET = "satweave_1"
OBJECT_URL = f"https://storage.googleapis.com/{BUCKET}"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"

ARCHIVE_STORE = "zarr/2016_to_2025/mosaic.zarr"
ARCHIVE_EPOCH = datetime(2016, 1, 1, tzinfo=timezone.utc)
ARCHIVE_STEP = timedelta(minutes=30)
LIVE_PREFIX = "zarr/2026_to_present"
LIVE_START = datetime(2026, 1, 1, tzinfo=timezone.utc)

NLAT, NLON = 1801, 3600
GRID_DEG = 0.1

# Bands that every constellation member provides, Meteosat IODC included. The
# rest are NaN over India (see the SatWeave band coverage table).
IR = "mosaic_11200_nm"      # longwave IR window: cloud-top temperature
WV_UPPER = "mosaic_6200_nm"  # upper-tropospheric water vapour
WV_MID = "mosaic_7330_nm"    # mid-tropospheric water vapour
IR_SPLIT = "mosaic_12400_nm"  # split window, paired with 11.2 um
BANDS: tuple[str, ...] = (IR, WV_UPPER, WV_MID, IR_SPLIT)

TIMEOUT = 60

_local = threading.local()


class _ThreadSession:
    """One requests.Session per thread: the backfill reads frames in parallel."""

    def __getattr__(self, name):
        if not hasattr(_local, "session"):
            _local.session = requests.Session()
        return getattr(_local.session, name)


_session = _ThreadSession()


class FrameMissing(Exception):
    """The frame (or one of its bands) does not exist in the bucket."""


def _utc(t: datetime) -> datetime:
    if t.tzinfo is None:
        raise ValueError(f"naive datetime {t!r}: pass an aware UTC time")
    return t.astimezone(timezone.utc)


def lat_of_row(row: int) -> float:
    return 90.0 - row * GRID_DEG


def lon_of_col(col: int) -> float:
    return col * GRID_DEG


def store_for(frame_time: datetime) -> tuple[str, int]:
    """Return (store path, time index within the store) for a frame.

    Frames before 2026 come from the 30-minute archive; from 2026 each hourly
    frame is its own store with a single time step.
    """
    t = _utc(frame_time)
    if t.minute or t.second or t.microsecond:
        raise ValueError(f"{t:%Y-%m-%dT%H:%M} is not on the hour; only hourly frames are used")
    if t >= LIVE_START:
        return f"{LIVE_PREFIX}/{t:%Y%m%dT%H%M%S}/mosaic.zarr", 0
    if t < ARCHIVE_EPOCH:
        raise ValueError(f"{t:%Y-%m-%d} is before the SatWeave archive")
    index, rem = divmod(t - ARCHIVE_EPOCH, ARCHIVE_STEP)
    if rem:
        raise ValueError(f"{t} is not on the archive's 30-minute grid")
    return ARCHIVE_STORE, index


def _get_json(path: str) -> dict:
    r = _session.get(f"{OBJECT_URL}/{path}", timeout=TIMEOUT)
    if r.status_code == 404:
        raise FrameMissing(path)
    r.raise_for_status()
    return r.json()


@lru_cache(maxsize=256)
def check_band(store: str, band: str) -> int:
    """Assert the layout this module depends on; return the store's time length.

    Cached per (store, band): the archive is checked once per process, a live
    store once per frame (four ~1.5 KB requests).
    """
    meta = _get_json(f"{store}/{band}/zarr.json")
    where = f"{store}/{band}"

    shape = meta["shape"]
    chunk = meta["chunk_grid"]["configuration"]["chunk_shape"]
    if shape[1:] != [NLAT, NLON] or chunk != [1, NLAT, NLON]:
        raise RuntimeError(f"{where}: expected whole-globe chunks, got shape={shape} chunk={chunk}")
    if meta["data_type"] != "float32":
        raise RuntimeError(f"{where}: expected float32, got {meta['data_type']}")

    codecs = [c["name"] for c in meta["codecs"]]
    endian = meta["codecs"][0].get("configuration", {}).get("endian")
    if codecs != ["bytes", "zstd"] or endian != "little":
        raise RuntimeError(
            f"{where}: codecs {codecs} ({endian}); partial streaming needs exactly "
            "little-endian bytes + zstd"
        )
    if meta.get("chunk_key_encoding", {}).get("configuration", {}).get("separator") != "/":
        raise RuntimeError(f"{where}: unexpected chunk key encoding")
    return int(shape[0])


def _coord(store: str, name: str) -> np.ndarray:
    r = _session.get(f"{OBJECT_URL}/{store}/{name}/c/0", timeout=TIMEOUT)
    if r.status_code == 404:
        raise FrameMissing(f"{store}/{name}")
    r.raise_for_status()
    return np.frombuffer(zstandard.ZstdDecompressor().decompressobj().decompress(r.content), "<f8")


@lru_cache(maxsize=256)
def check_grid(store: str) -> None:
    """Assert lat runs +90 -> -90 and lon 0 -> 359.9 at 0.1 deg.

    Row/column indices are computed from that formula, and the early hang-up in
    `decode_rows` is only correct if north comes first.
    """
    lat, lon = _coord(store, "latitude"), _coord(store, "longitude")
    want_lat = 90.0 - np.arange(NLAT) * GRID_DEG
    want_lon = np.arange(NLON) * GRID_DEG
    if lat.shape != want_lat.shape or not np.allclose(lat, want_lat, atol=1e-6):
        raise RuntimeError(f"{store}: latitude grid is not 90..-90 at {GRID_DEG} deg")
    if lon.shape != want_lon.shape or not np.allclose(lon, want_lon, atol=1e-6):
        raise RuntimeError(f"{store}: longitude grid is not 0..359.9 at {GRID_DEG} deg")


@lru_cache(maxsize=4)
def _archive_times() -> np.ndarray:
    """The archive's time coordinate (minutes since 2016-01-01), ~1.4 MB once."""
    meta = _get_json(f"{ARCHIVE_STORE}/time/zarr.json")
    if meta["attributes"]["units"] != "minutes since 2016-01-01 00:00:00":
        raise RuntimeError(f"archive time units changed: {meta['attributes']['units']}")
    n = meta["shape"][0]
    step = meta["chunk_grid"]["configuration"]["chunk_shape"][0]
    parts = []
    for k in range((n + step - 1) // step):
        r = _session.get(f"{OBJECT_URL}/{ARCHIVE_STORE}/time/c/{k}", timeout=TIMEOUT)
        r.raise_for_status()
        parts.append(np.frombuffer(zstandard.ZstdDecompressor().decompressobj().decompress(r.content), "<i8"))
    return np.concatenate(parts)[:n]


def _verify_archive_index(index: int, frame_time: datetime) -> None:
    """The archive is regular on paper; check the actual coordinate anyway.

    A single missing step anywhere before `index` would shift every later lookup
    by 30 minutes -- every feature plausible, every one from the wrong time.
    """
    times = _archive_times()
    expected = int((_utc(frame_time) - ARCHIVE_EPOCH) / timedelta(minutes=1))
    if index >= len(times) or int(times[index]) != expected:
        raise RuntimeError(f"archive time index {index} is not {frame_time:%Y-%m-%dT%H:%M}Z")


def decode_rows(stream, n_rows: int) -> np.ndarray:
    """Decompress just enough of a zstd chunk stream to yield its first rows.

    `stream` is any binary file-like object holding the compressed chunk.
    Returns float32 of shape (n_rows, NLON).
    """
    need = n_rows * NLON * 4
    reader = zstandard.ZstdDecompressor().stream_reader(stream, read_across_frames=True)
    buf = bytearray()
    while len(buf) < need:
        block = reader.read(min(1 << 20, need - len(buf)))
        if not block:
            raise RuntimeError(f"chunk ended after {len(buf)} of {need} bytes")
        buf += block
    return np.frombuffer(bytes(buf), dtype="<f4").reshape(n_rows, NLON)


def read_rows(frame_time: datetime, band: str, n_rows: int) -> tuple[np.ndarray, int]:
    """Rows [0, n_rows) of one band of one frame, plus compressed bytes fetched."""
    if not 0 < n_rows <= NLAT:
        raise ValueError(f"n_rows={n_rows}")
    store, index = store_for(frame_time)
    check_grid(store)
    length = check_band(store, band)
    if index >= length:
        raise FrameMissing(f"{store} has {length} steps, wanted {index}")
    if store == ARCHIVE_STORE:
        _verify_archive_index(index, frame_time)

    url = f"{OBJECT_URL}/{store}/{band}/c/{index}/0/0"
    with _session.get(url, stream=True, timeout=TIMEOUT) as r:
        if r.status_code == 404:
            raise FrameMissing(url)
        r.raise_for_status()
        rows = decode_rows(r.raw, n_rows)
        fetched = r.raw.tell()
    return rows, fetched


def live_published_at(frame_time: datetime) -> datetime | None:
    """When the frame's 11.2 um chunk was written: the real availability time."""
    store, _ = store_for(frame_time)
    if store == ARCHIVE_STORE:
        return None
    name = f"{store}/{IR}/c/0/0/0"
    r = _session.get(f"{LIST_URL}/{requests.utils.quote(name, safe='')}",
                     params={"fields": "timeCreated"}, timeout=TIMEOUT)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return datetime.fromisoformat(r.json()["timeCreated"].replace("Z", "+00:00"))


def list_live_frames(after: datetime | None = None) -> list[datetime]:
    """Hourly live frames present in the bucket, oldest first, strictly after `after`."""
    params = {"prefix": f"{LIVE_PREFIX}/", "delimiter": "/", "fields": "prefixes,nextPageToken"}
    if after is not None:
        # startOffset is lexicographic on the object name, which sorts by time.
        params["startOffset"] = f"{LIVE_PREFIX}/{_utc(after):%Y%m%dT%H%M%S}0"
    frames: list[datetime] = []
    while True:
        r = _session.get(LIST_URL, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        body = r.json()
        for p in body.get("prefixes", []):
            stamp = p.rstrip("/").rsplit("/", 1)[-1]
            try:
                t = datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if after is None or t > after:
                frames.append(t)
        if "nextPageToken" not in body:
            return sorted(frames)
        params["pageToken"] = body["nextPageToken"]
