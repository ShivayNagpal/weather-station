"""Offline tests: synthetic fields with answers known by construction."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
import zstandard

from sw.reduce import FEATURES, MIN_VALID_FRAC, footprint, reduce
from sw.source import BANDS, IR, IR_SPLIT, NLON, WV_MID, WV_UPPER, decode_rows

FP = footprint()


def field(ir=290.0, ir2=None, wv6=245.0, wv7=255.0):
    shape = FP.dist_km.shape
    ir2 = ir - 1.0 if ir2 is None else ir2
    return {
        IR: np.full(shape, ir, "f4"),
        IR_SPLIT: np.full(shape, ir2, "f4"),
        WV_UPPER: np.full(shape, wv6, "f4"),
        WV_MID: np.full(shape, wv7, "f4"),
    }


def test_footprint_centres_on_station():
    d = FP.dist_km
    r, c = np.unravel_index(np.argmin(d), d.shape)
    # Nearest 0.1 deg pixel to 29.3922 N 79.4522 E is (29.4, 79.5): ~4.7 km away.
    assert FP.row0 + r == 606 and FP.col0 + c == 795
    assert 4 < d[r, c] < 5.5
    # The window must fully contain the 100 km disc, with every edge outside it.
    assert d[0, :].min() > 100 and d[-1, :].min() > 100
    assert d[:, 0].min() > 100 and d[:, -1].min() > 100


def test_clear_sky_has_no_cold_cloud():
    out = reduce(field(), FP)
    assert set(out) == set(FEATURES)
    assert out["cold235_frac_100"] == 0 and out["cold220_frac_100"] == 0
    assert out["ir_min_25"] == out["ir_min_100"] == 290
    assert out["valid_frac_100"] == 1
    assert out["split_mean_50"] == pytest.approx(1.0)
    assert out["wvir_diff_max_100"] == pytest.approx(-45.0)


def test_storm_ring_appears_only_in_wider_radii():
    w = field()
    ring = (FP.dist_km > 60) & (FP.dist_km < 80)
    w[IR][ring] = 210.0
    w[WV_UPPER][ring] = 212.0
    out = reduce(w, FP)
    assert out["ir_min_25"] == 290 and out["ir_min_50"] == 290
    assert out["ir_min_100"] == 210
    assert out["cold235_frac_50"] == 0
    expected = ring[FP.dist_km <= 100].mean()
    assert out["cold235_frac_100"] == pytest.approx(expected, abs=1e-3)
    assert out["cold220_frac_100"] == pytest.approx(expected, abs=1e-3)
    assert out["wvir_diff_max_100"] == pytest.approx(2.0)


def test_invalid_pixels_are_excluded_not_counted_as_cold():
    w = field()
    w[IR][FP.dist_km < 30] = np.nan   # missing scan lines over the station
    w[IR][FP.dist_km > 90] = 0.0      # fill value, below valid range
    out = reduce(w, FP)
    assert out["ir_center"] is None
    assert out["ir_min_25"] is None
    assert out["ir_min_100"] == 290
    assert out["cold235_frac_100"] == 0
    assert 0.5 < out["valid_frac_100"] < 1


def test_mostly_missing_frame_emits_only_quality():
    w = field()
    w[IR][:] = np.nan
    w[IR][FP.dist_km < 30] = 290.0
    out = reduce(w, FP)
    assert out["valid_frac_100"] < MIN_VALID_FRAC
    assert all(out[k] is None for k in FEATURES if k != "valid_frac_100")


def test_decode_rows_stops_early_and_preserves_order():
    rows = 50
    full = np.arange(rows * NLON, dtype="<f4").reshape(rows, NLON)
    blob = zstandard.ZstdCompressor(level=1).compress(full.tobytes())
    got = decode_rows(io.BytesIO(blob), 7)
    assert got.shape == (7, NLON)
    np.testing.assert_array_equal(got, full[:7])


def test_decode_rows_rejects_short_chunk():
    blob = zstandard.ZstdCompressor().compress(np.zeros((2, NLON), "<f4").tobytes())
    with pytest.raises(RuntimeError, match="chunk ended"):
        decode_rows(io.BytesIO(blob), 3)


def test_ir_window_is_oriented_and_masks_invalid():
    from sw.extract import ir_window
    w = field()
    w[IR][0, 0] = np.nan
    w[IR][-1, -1] = 200.0
    out = ir_window(w, FP)
    assert out["rows"] == FP.dist_km.shape[0] and out["cols"] == FP.dist_km.shape[1]
    assert out["k"][0][0] is None and out["k"][-1][-1] == 200.0
    # Top-left pixel is north-west of the station.
    assert out["lat0"] > 29.39 and out["lon0"] < 79.45
    assert out["lat0"] - (out["rows"] - 1) * out["step"] < 29.39
