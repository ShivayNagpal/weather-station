"""Turn the pixels around the station into one row of numbers per frame.

This is the only feature engineering that cannot live in `weather_features()`:
SQL never sees the imagery. Backfill and live ingest therefore both call THIS
function, and every stored row records REDUCER_VERSION. Changing anything that
alters the output -- a radius, a threshold, the station, the validity rule --
means bumping REDUCER_VERSION and re-running the backfill, or training rows and
live rows will mean different things.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .source import BANDS, GRID_DEG, IR, IR_SPLIT, NLAT, NLON, WV_MID, WV_UPPER

REDUCER_VERSION = 2  # v2: compass-sector features

# Nainital, Kumaon Himalaya, ~2000 m.
STATION_LAT = 29.3922
STATION_LON = 79.4522

RADII_KM = (25, 50, 100)

# Compass sectors over an annulus: where nearby cloud sits, not just how much.
# No wind data is used; LightGBM pairs the sectors with day-of-year itself
# (monsoon flow from the south-east, winter western disturbances from the west).
# The inner 25 km is excluded because ir_min_25 already covers it.
SECTORS = ("n", "ne", "e", "se", "s", "sw", "w", "nw")
SECTOR_INNER_KM = 25
SECTOR_OUTER_KM = 150

# Brightness temperatures outside this range are fill or glitches (SatWeave's
# declared valid_range for the thermal bands).
VALID_RANGE_K = (150.0, 350.0)

# Below this share of valid IR pixels within 100 km, the frame is a missing
# scan sector or limb artifact, not weather: emit nothing rather than features
# computed from a sliver of the disc.
MIN_VALID_FRAC = 0.5

# Cold-cloud thresholds. 235 K is the conventional deep-convection cutoff;
# 220 K picks out the most vigorous cores.
COLD_K = 235.0
VERY_COLD_K = 220.0

EARTH_RADIUS_KM = 6371.0

FEATURES: tuple[str, ...] = (
    "ir_center",
    "ir_min_25",
    "ir_min_50",
    "ir_min_100",
    "ir_mean_50",
    "cold235_frac_50",
    "cold235_frac_100",
    "cold220_frac_100",
    "wv62_mean_50",
    "wv73_mean_50",
    "split_mean_50",
    "wvir_diff_max_100",
    "valid_frac_100",
    *(f"sec_{s}_ir_min" for s in SECTORS),
    *(f"sec_{s}_cold235_frac" for s in SECTORS),
)


@dataclass(frozen=True)
class Footprint:
    """The pixel window around the station and each pixel's distance to it."""

    row0: int
    col0: int
    dist_km: np.ndarray  # (rows, cols)
    sector: np.ndarray   # (rows, cols) index into SECTORS by bearing from the station

    @property
    def rows(self) -> slice:
        return slice(self.row0, self.row0 + self.dist_km.shape[0])

    @property
    def cols(self) -> slice:
        return slice(self.col0, self.col0 + self.dist_km.shape[1])

    @property
    def rows_to_read(self) -> int:
        """How many rows from the top of the globe must be decoded."""
        return self.rows.stop


def footprint(lat: float = STATION_LAT, lon: float = STATION_LON,
              radius_km: float = SECTOR_OUTER_KM) -> Footprint:
    lon = lon % 360.0
    row_c = round((90.0 - lat) / GRID_DEG)
    col_c = round(lon / GRID_DEG)

    # Pixel-centre distances are what decide membership, so pad the window by a
    # pixel beyond the radius in each direction and let the mask do the rest.
    m_rows = math.ceil(radius_km / 111.2 / GRID_DEG) + 1
    m_cols = math.ceil(radius_km / (111.32 * math.cos(math.radians(lat))) / GRID_DEG) + 1
    row0, col0 = row_c - m_rows, col_c - m_cols
    row1, col1 = row_c + m_rows + 1, col_c + m_cols + 1
    if row0 < 0 or row1 > NLAT or col0 < 0 or col1 > NLON:
        raise ValueError("window crosses the grid edge; wraparound is not implemented")

    plat = np.radians(90.0 - np.arange(row0, row1) * GRID_DEG)[:, None]
    plon = np.radians(np.arange(col0, col1) * GRID_DEG)[None, :]
    slat, slon = math.radians(lat), math.radians(lon)
    a = (np.sin((plat - slat) / 2) ** 2
         + math.cos(slat) * np.cos(plat) * np.sin((plon - slon) / 2) ** 2)
    dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

    # Initial great-circle bearing from the station, 0 = north, clockwise.
    dlon = plon - slon
    bearing = np.degrees(np.arctan2(
        np.sin(dlon) * np.cos(plat),
        math.cos(slat) * np.sin(plat) - math.sin(slat) * np.cos(plat) * np.cos(dlon),
    )) % 360
    width = 360 / len(SECTORS)
    sector = (((bearing + width / 2) % 360) // width).astype(int)
    return Footprint(row0=row0, col0=col0, dist_km=dist, sector=sector)


def _valid(a: np.ndarray) -> np.ndarray:
    lo, hi = VALID_RANGE_K
    return np.isfinite(a) & (a >= lo) & (a <= hi)


def _f(x) -> float | None:
    return None if x is None else round(float(x), 3)


def reduce(window: dict[str, np.ndarray], fp: Footprint) -> dict[str, float | None]:
    """Features for one frame. `window[band]` has the footprint's shape.

    Every value is None when the frame is too incomplete to trust, so a NULL in
    the table always means "no usable image", never a partial one.
    """
    for band in BANDS:
        if window[band].shape != fp.dist_km.shape:
            raise ValueError(f"{band}: window {window[band].shape} != footprint {fp.dist_km.shape}")

    d = fp.dist_km
    ir, ir2 = window[IR], window[IR_SPLIT]
    wv6, wv7 = window[WV_UPPER], window[WV_MID]
    ok_ir, ok_ir2, ok_wv6, ok_wv7 = _valid(ir), _valid(ir2), _valid(wv6), _valid(wv7)

    within = {r: d <= r for r in RADII_KM}
    valid_frac = ok_ir[within[100]].mean()

    out: dict[str, float | None] = dict.fromkeys(FEATURES)
    out["valid_frac_100"] = _f(valid_frac)
    if valid_frac < MIN_VALID_FRAC:
        return out

    def stat(fn, values):
        return _f(fn(values)) if values.size else None

    centre = np.unravel_index(np.argmin(d), d.shape)
    out["ir_center"] = _f(ir[centre]) if ok_ir[centre] else None

    for r in RADII_KM:
        out[f"ir_min_{r}"] = stat(np.min, ir[within[r] & ok_ir])

    ir50, ir100 = ir[within[50] & ok_ir], ir[within[100] & ok_ir]
    out["ir_mean_50"] = stat(np.mean, ir50)
    out["cold235_frac_50"] = stat(lambda v: (v < COLD_K).mean(), ir50)
    out["cold235_frac_100"] = stat(lambda v: (v < COLD_K).mean(), ir100)
    out["cold220_frac_100"] = stat(lambda v: (v < VERY_COLD_K).mean(), ir100)

    out["wv62_mean_50"] = stat(np.mean, wv6[within[50] & ok_wv6])
    out["wv73_mean_50"] = stat(np.mean, wv7[within[50] & ok_wv7])

    # 11.2 - 12.4 um: large for thin cirrus and moist low levels, near zero for
    # thick opaque cloud.
    both = within[50] & ok_ir & ok_ir2
    out["split_mean_50"] = stat(np.mean, (ir - ir2)[both])

    # 6.2 - 11.2 um. Strongly negative over clear ground, approaching zero or
    # positive only where cloud tops reach the upper troposphere. Unlike the raw
    # 11.2 um thresholds it is not fooled by cold, snow-covered Himalayan peaks
    # inside the 100 km ring.
    both = within[100] & ok_ir & ok_wv6
    out["wvir_diff_max_100"] = stat(np.max, (wv6 - ir)[both])

    ring = (d > SECTOR_INNER_KM) & (d <= SECTOR_OUTER_KM) & ok_ir
    for k, name in enumerate(SECTORS):
        vals = ir[ring & (fp.sector == k)]
        out[f"sec_{name}_ir_min"] = stat(np.min, vals)
        out[f"sec_{name}_cold235_frac"] = stat(lambda v: (v < COLD_K).mean(), vals)

    return out
