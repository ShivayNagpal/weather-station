#!/usr/bin/env python3
"""Stage 3: does WeatherNext 3 make the station's forecasts better?

Trains the existing LightGBM setup twice per target, once on the station's own
features (what ships today) and once with WeatherNext features added, and scores
both against what the roof actually read. Nothing is published or uploaded.

Run it with the modelling environment, so models match the production retrain:
    ../modelling/.venv/bin/python backtest.py [--quick] [--horizons 1,3,6,24]

The rules that keep this honest:

  * The roof is the truth. Every target and score is the station's own reading.
  * No hindsight. A feature row at time t only sees a WeatherNext run that was
    already published by t: its real Earth Engine ingestion time for runs
    released live, and init + 8.5 h for history that Google backfilled later
    (95% of live releases were out by then; see probe.py), each plus 45 min
    for the live ingest to fetch it (wnstore.availability).
  * Two scores per target. All history, chronological cross-validation; and the
    live period alone (from 2026-08-26), trained only on what came before it.
    WeatherNext may have been trained on weather overlapping the older history,
    so the live period is the number to trust.
  * Same rows for every competitor. Baselines that need WeatherNext fall back to
    persistence on the few rows that have no run.

WeatherNext features are built here in Python for the experiment. If they ship,
they move into the weather_features() SQL function so training and inference
share one definition, like every other feature.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
MODELLING = HERE.parent / "modelling"
sys.path.insert(0, str(MODELLING))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, mean_absolute_error  # noqa: E402
from wx import baselines  # noqa: E402
from wx.data import FEATURE_COLUMNS, HISTORY_START, drop_warmup, fetch_features  # noqa: E402
from wx.evaluate import hourly_rain_frame  # noqa: E402
from wx.labels import _lookup_future, add_targets, rain_target  # noqa: E402
from wx.models import fit_classifier, fit_regressor  # noqa: E402
from wx.validation import forward_chaining_splits  # noqa: E402

from wnstore import availability  # noqa: E402

DATA = HERE / "data"
LIVE_START = pd.Timestamp("2026-08-26", tz="UTC")
MAX_LEAD = 48
DEFAULT_HORIZONS = (1, 2, 3, 6, 12, 24)
# Train/test gap must exceed the longest horizon, or the last training labels
# describe weather inside the test period.
GAP = pd.Timedelta("48h")
# Same idea as satellite dropout in wx/models.py: blank some rows so every
# WeatherNext split learns a missing-value branch, and a dead feed degrades to
# station-only behaviour.
WN_DROPOUT = 0.10

# Short names for the WeatherNext columns the features use.
WN_VARS = {
    "t": "temperature_2m_mean",
    "t10": "temperature_2m_p10",
    "t90": "temperature_2m_p90",
    "t5": "station_head_temperature_2m_mean",
    "d": "dewpoint_temperature_2m_mean",
    "cloud": "total_cloud_cover_mean",
    "sun": "surface_solar_radiation_downwards_1hr_mean",
    "rain": "total_precipitation_1hr_mean",
    "rain75": "total_precipitation_1hr_p75",
    "rain90": "total_precipitation_1hr_p90",
    "imerg": "imerg_tp_1hr_mean",
    "wind": "wind_speed_10m_mean",
    "mslp": "mean_sea_level_pressure_mean",
}

COMMON = ["wn_run_age_h", "wn_temp_gap_now", "wn_temp5_gap_now", "wn_dew_gap_now",
          "wn_cloud_now", "wn_rain_3h_mean", "wn_rain_3h_p75", "wn_rain_3h_p90",
          "wn_imerg_3h_mean"]


def per_horizon(h: int) -> list[str]:
    return [f"wn_temp_change_{h}", f"wn_temp5_change_{h}", f"wn_dew_change_{h}",
            f"wn_cloud_change_{h}", f"wn_sun_next_{h}", f"wn_spread_{h}",
            f"wn_wind_{h}", f"wn_mslp_change_{h}"]


# --------------------------------------------------------------------------- data


def station_features(refresh: bool) -> pd.DataFrame:
    cache = DATA / "station_features.parquet"
    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        print(f"Station features from cache: {len(df):,} rows "
              f"(--refresh to refetch)", flush=True)
        return df
    print("Fetching station features from Supabase ...", flush=True)
    df = drop_warmup(fetch_features(HISTORY_START))
    df.to_parquet(cache, index=False)
    return df


class WeatherNext:
    """All runs as dense [run, lead] arrays, plus when each became usable."""

    def __init__(self) -> None:
        files = sorted(DATA.glob("wn3_point_*.parquet"))
        if not files:
            raise SystemExit("No data/wn3_point_*.parquet files; run backfill.py first")
        wn = pd.concat([pd.read_parquet(f, columns=["init", "lead", *WN_VARS.values()])
                        for f in files], ignore_index=True)
        wn["init"] = wn["init"].astype("datetime64[ns, UTC]")

        runs = pd.read_parquet(DATA / "runs.parquet")
        runs["init"] = runs["init"].astype("datetime64[ns, UTC]")
        runs["ingested"] = runs["ingested"].astype("datetime64[ns, UTC]")
        runs = runs[runs["init"].isin(wn["init"].unique())].sort_values("init")
        # Same rule weathernext_runs.available_at stores (wnstore.availability).
        source, runs["available"] = availability(runs["init"], runs["ingested"])
        live = source == "live"
        self.runs = runs.reset_index(drop=True)  # position = run index, in init order
        self.inits = self.runs["init"].dt.tz_convert(None).to_numpy()  # datetime64[ns]

        n = len(self.inits)
        ri = np.searchsorted(self.inits, wn["init"].dt.tz_convert(None).to_numpy())
        li = wn["lead"].to_numpy().astype(int) - 1
        self.arr = {}
        for short, col in WN_VARS.items():
            a = np.full((n, MAX_LEAD), np.nan, dtype="float32")
            a[ri, li] = wn[col].to_numpy()
            self.arr[short] = a
        first_live = runs.loc[live, "init"].min()
        print(f"WeatherNext: {n:,} runs, {live.sum():,} released live"
              + (f" (from {first_live:%Y-%m-%d})" if live.any() else ""), flush=True)

    def newest_run(self, times: pd.Series) -> np.ndarray:
        """Index of the newest run already usable at each time, or -1."""
        r = self.runs.sort_values("available")
        # Newest run among everything available so far: a late release must not
        # make an older run look newest. Indices follow init order.
        r = r.assign(newest=pd.Series(r.index, index=r.index).cummax())
        left = pd.DataFrame({"t": times.reset_index(drop=True), "pos": np.arange(len(times))}).sort_values("t")
        m = pd.merge_asof(left, r[["available", "newest"]], left_on="t", right_on="available")
        newest = m.sort_values("pos")["newest"].to_numpy()
        return np.where(np.isnan(newest), -1, np.nan_to_num(newest, nan=-1)).astype(int)

    def at(self, var: str, idx: np.ndarray, lead: np.ndarray) -> np.ndarray:
        """Value at a fractional lead (hours), interpolated between hourly steps."""
        a = self.arr[var]
        lo = np.floor(lead).astype(int)
        frac = lead - lo
        lo = np.where(frac == 0, lo - 1, lo)  # exact hours read their own step
        frac = np.where(frac == 0, 1.0, frac)
        ok = (idx >= 0) & (lo >= 1) & (lo + 1 <= MAX_LEAD)
        i, l0 = np.where(ok, idx, 0), np.clip(lo, 1, MAX_LEAD - 1)
        v0, v1 = a[i, l0 - 1], a[i, l0]
        return np.where(ok, v0 + (v1 - v0) * frac, np.nan)


def add_wn_features(df: pd.DataFrame, wn: WeatherNext, horizons: tuple[int, ...]) -> pd.DataFrame:
    out = df.copy()
    idx = wn.newest_run(out["feature_time"])
    init = np.where(idx >= 0, wn.inits[np.clip(idx, 0, None)].astype("int64"), 0)
    lead0 = (out["feature_time"].astype("int64").to_numpy() - init) / 3.6e12
    lead0 = np.where(idx >= 0, lead0, np.nan)
    at = lambda v, k: wn.at(v, idx, lead0 + k)  # noqa: E731

    t_now, d_now = at("t", 0), at("d", 0)
    out["wn_run_age_h"] = lead0
    out["wn_temp_gap_now"] = out["temperature"] - t_now
    out["wn_temp5_gap_now"] = out["temperature"] - at("t5", 0)
    out["wn_dew_gap_now"] = out["dewpoint"] - d_now
    out["wn_cloud_now"] = at("cloud", 0)
    # Sum of each hour's statistic; a sum of p90s is not the p90 of the sum, but
    # it ranks "how wet the wet members are" the same way.
    for stat, var in [("mean", "rain"), ("p75", "rain75"), ("p90", "rain90")]:
        out[f"wn_rain_3h_{stat}"] = sum(at(var, k) for k in (1, 2, 3))
    out["wn_imerg_3h_mean"] = sum(at("imerg", k) for k in (1, 2, 3))

    for h in horizons:
        out[f"wn_temp_change_{h}"] = at("t", h) - t_now
        out[f"wn_temp5_change_{h}"] = at("t5", h) - at("t5", 0)
        out[f"wn_dew_change_{h}"] = at("d", h) - d_now
        out[f"wn_cloud_change_{h}"] = at("cloud", h) - out["wn_cloud_now"]
        out[f"wn_sun_next_{h}"] = np.nanmean(np.stack([at("sun", k) for k in range(1, h + 1)]), axis=0)
        out[f"wn_spread_{h}"] = at("t90", h) - at("t10", h)
        out[f"wn_wind_{h}"] = at("wind", h)
        out[f"wn_mslp_change_{h}"] = at("mslp", h) - at("mslp", 0)
        out[f"_wn_temp_at_{h}"] = at("t", h)  # baseline helper, never a feature
    return out


def add_long_targets(df: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """add_targets() covers 1/2/3/6 h; build any others the same way."""
    out = df
    for h in horizons:
        if f"target_temp_{h}h" in out.columns:
            continue
        fut = _lookup_future(out, ["temperature"], pd.Timedelta(hours=h))
        out[f"target_temp_{h}h"] = fut["temperature"].to_numpy()
        out[f"target_temp_delta_{h}h"] = fut["temperature"].to_numpy() - out["temperature"].to_numpy()
    return out


def wn_dropout(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    blank = np.random.default_rng(1).random(len(out)) < WN_DROPOUT
    out.loc[blank, cols] = np.nan
    return out


# --------------------------------------------------------------------------- scoring


def splits(times: pd.Series):
    for k, (tr, te) in enumerate(forward_chaining_splits(times, gap=GAP), 1):
        yield f"fold {k}", tr, te
    tr = (times < LIVE_START - GAP).to_numpy()
    te = (times >= LIVE_START).to_numpy()
    if tr.sum() > 500 and te.sum() > 50:
        yield "live", tr, te


def temperature(df: pd.DataFrame, h: int, verbose: bool) -> dict:
    abs_t, delta_t = f"target_temp_{h}h", f"target_temp_delta_{h}h"
    use = df[df[abs_t].notna()].reset_index(drop=True)
    wn_cols = COMMON + per_horizon(h)
    rows, importance = [], None
    for name, tr, te in splits(use["feature_time"]):
        train, test = use[tr], use[te]
        truth = test[abs_t].to_numpy(float)
        now = test["temperature"].to_numpy(float)
        if verbose:
            print(f"    +{h}h {name}: train {tr.sum():,} test {te.sum():,}", flush=True)

        m_st = fit_regressor(train, delta_t, FEATURE_COLUMNS)
        m_wn = fit_regressor(wn_dropout(train, wn_cols), delta_t, FEATURE_COLUMNS + wn_cols)

        wn_trend = now + test[f"wn_temp_change_{h}"].fillna(0).to_numpy(float)
        # WeatherNext's own temperature plus the roof's usual gap at that hour.
        helper = f"_wn_temp_at_{h}"
        ist = lambda d: (d["feature_time"] + pd.Timedelta(hours=h)).dt.tz_convert("Asia/Kolkata").dt.hour  # noqa: E731
        gap = (train[abs_t] - train[helper]).groupby(ist(train)).mean()
        corrected = test[helper] + ist(test).map(gap).fillna(gap.mean())
        corrected = corrected.fillna(test["temperature"]).to_numpy(float)

        rows.append({
            "window": name, "n": int(te.sum()),
            "persistence": mean_absolute_error(truth, baselines.persistence(test)),
            "climatology": mean_absolute_error(truth, baselines.diurnal_climatology(train, test, abs_t)),
            "wn_trend": mean_absolute_error(truth, wn_trend),
            "wn_corrected": mean_absolute_error(truth, corrected),
            "station_model": mean_absolute_error(truth, now + m_st.predict(test[FEATURE_COLUMNS])),
            "station_plus_wn": mean_absolute_error(truth, now + m_wn.predict(test[FEATURE_COLUMNS + wn_cols])),
        })
        if name == "live":
            gain = pd.Series(m_wn.booster_.feature_importance("gain"), index=FEATURE_COLUMNS + wn_cols)
            importance = (gain / gain.sum()).sort_values(ascending=False)
    return {"rows": rows, "importance": importance}


def rain(df: pd.DataFrame, verbose: bool) -> dict:
    target = rain_target()
    use = hourly_rain_frame(df)
    wn_cols = COMMON + per_horizon(3)
    rows, importance = [], None
    for name, tr, te in splits(use["feature_time"]):
        train, test = use[tr], use[te]
        truth = test[target].to_numpy(int)
        if truth.sum() == 0 or train[target].sum() < 20:
            if verbose:
                print(f"    rain {name}: skipped, too few rain events", flush=True)
            continue
        if verbose:
            print(f"    rain {name}: train {tr.sum():,} test {te.sum():,}, "
                  f"{truth.sum()} rainy hours", flush=True)
        m_st = fit_classifier(train, target, FEATURE_COLUMNS)
        m_wn = fit_classifier(wn_dropout(train, wn_cols), target, FEATURE_COLUMNS + wn_cols)
        lr_cols = ["wn_rain_3h_mean", "wn_rain_3h_p90"]
        lr = LogisticRegression().fit(train[lr_cols].fillna(0), train[target])
        rows.append({
            "window": name, "n": int(te.sum()), "rainy": int(truth.sum()),
            "base_rate": brier_score_loss(truth, baselines.rain_base_rate(train, test, target)),
            "wn_only": brier_score_loss(truth, lr.predict_proba(test[lr_cols].fillna(0))[:, 1]),
            "station_model": brier_score_loss(truth, m_st.predict_proba(test[FEATURE_COLUMNS])[:, 1]),
            "station_plus_wn": brier_score_loss(truth, m_wn.predict_proba(test[FEATURE_COLUMNS + wn_cols])[:, 1]),
        })
        if name == "live":
            base = m_wn.estimator.estimator if hasattr(m_wn, "estimator") else None
            booster = getattr(base, "booster_", None)
            if booster is not None:
                gain = pd.Series(booster.feature_importance("gain"), index=FEATURE_COLUMNS + wn_cols)
                importance = (gain / gain.sum()).sort_values(ascending=False)
    return {"rows": rows, "importance": importance}


def summarise(label: str, res: dict, unit: str, columns: list[str]) -> dict:
    df = pd.DataFrame(res["rows"])
    if df.empty:
        print(f"\n  {label}: no usable windows")
        return {}
    cv = df[df["window"] != "live"][columns].mean()
    live = df[df["window"] == "live"][columns].mean() if (df["window"] == "live").any() else None
    print(f"\n  {label} ({unit}, lower is better)")
    print(f"    {'':<18}{'all history':>14}{'live period':>14}")
    for c in columns:
        lv = f"{live[c]:>14.3f}" if live is not None else f"{'n/a':>14}"
        print(f"    {c:<18}{cv[c]:>14.3f}{lv}")
    out = {"all_history": cv.round(4).to_dict(),
           "live": live.round(4).to_dict() if live is not None else None}
    for window, s in [("all history", cv), ("live period", live)]:
        if s is None:
            continue
        gain = (1 - s["station_plus_wn"] / s["station_model"]) * 100
        print(f"    WeatherNext changes error by {-gain:+.1f}% ({window})")
    if res.get("importance") is not None:
        top = res["importance"].head(8)
        print("    top features (live model, share of gain): " +
              ", ".join(f"{k} {v:.0%}" for k, v in top.items()))
        out["importance"] = res["importance"].head(15).round(4).to_dict()
    return out


# --------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default=",".join(map(str, DEFAULT_HORIZONS)))
    ap.add_argument("--quick", action="store_true", help="use every third row (15-min steps)")
    ap.add_argument("--refresh", action="store_true", help="refetch station features")
    ap.add_argument("--no-rain", action="store_true")
    args = ap.parse_args()
    horizons = tuple(int(h) for h in args.horizons.split(","))

    load_dotenv(MODELLING / ".env")
    t0 = time.time()
    df = station_features(args.refresh)
    df["feature_time"] = pd.to_datetime(df["feature_time"], utc=True).astype("datetime64[ns, UTC]")
    df = add_long_targets(add_targets(df), horizons)
    if args.quick:
        df = df[df["feature_time"].dt.minute % 15 == 0].reset_index(drop=True)
    wn = WeatherNext()
    # Rain always uses the 3 h WeatherNext features, whichever horizons were asked for.
    df = add_wn_features(df, wn, tuple(sorted(set(horizons) | {3})))
    have = df["wn_run_age_h"].notna().mean()
    print(f"{len(df):,} rows, {have:.1%} with a usable WeatherNext run; "
          f"run age median {df['wn_run_age_h'].median():.1f} h", flush=True)

    results = {"horizons": horizons, "quick": args.quick, "live_start": str(LIVE_START.date())}
    t_cols = ["persistence", "climatology", "wn_trend", "wn_corrected", "station_model", "station_plus_wn"]
    for h in horizons:
        print(f"\nTemperature +{h} h ...", flush=True)
        results[f"temp_{h}h"] = summarise(f"Temperature +{h} h", temperature(df, h, True), "MAE degC", t_cols)
    if not args.no_rain:
        print("\nRain within 3 h ...", flush=True)
        results["rain_3h"] = summarise("Rain within 3 h", rain(df, True), "Brier",
                                       ["base_rate", "wn_only", "station_model", "station_plus_wn"])

    out = DATA / f"backtest_results{'_quick' if args.quick else ''}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nSaved {out.relative_to(HERE)} in {(time.time() - t0) / 60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
