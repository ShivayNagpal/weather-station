#!/usr/bin/env python3
"""Which feature groups actually earn their place?

Grouped permutation importance, chosen on one period and confirmed on another:

  1. Select: train before 2026-06-01, measure on 2026-06-01 .. 2026-08-23.
     For each group, shuffle its columns together and record how much the error
     rises. Related columns are shuffled as one, because shuffling one of several
     near-duplicates (pressure deltas, rain sums) barely hurts and would wrongly
     look useless.
  2. Keep a group if it matters for any target (one shared feature list, which
     is how the Edge Function scores today).
  3. Confirm: retrain full and slim on everything before the live period and
     score both on the live period, which played no part in choosing.

Run with the modelling environment:
    ../modelling/.venv/bin/python importance.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import backtest as bt
from backtest import (COMMON, DATA, FEATURE_COLUMNS, GAP, LIVE_START, add_long_targets,
                      add_wn_features, fit_classifier, fit_regressor, hourly_rain_frame,
                      per_horizon, rain_target, station_features, wn_dropout)
from wx.labels import add_targets

SELECT_START = pd.Timestamp("2026-06-01", tz="UTC")
SELECT_END = LIVE_START - GAP
HORIZONS = (1, 2, 3, 6, 12, 24)
REPEATS = 5
# A group is worth keeping if scrambling it raises the error by at least this
# share of the error, for at least one target.
KEEP_THRESHOLD = 0.005
# The model predicts a change that is added back to this; never drop it.
ALWAYS = ["temperature"]

STATION_GROUPS = {
    "current temperature": ["temperature"],
    "temperature history": [c for c in FEATURE_COLUMNS if c.startswith("temp_")],
    "humidity": [c for c in FEATURE_COLUMNS if c.startswith("humidity")],
    "dew point": ["dewpoint", "dewpoint_depression"],
    "pressure": [c for c in FEATURE_COLUMNS if c.startswith("pressure")],
    "station rain": [c for c in FEATURE_COLUMNS if c.startswith("rain_mm")],
    "particulates": [c for c in FEATURE_COLUMNS if c.startswith("pm_")],
    "time of day": ["tod_sin", "tod_cos"],
    "season": ["doy_sin", "doy_cos"],
    "reading count": ["obs_count_6h"],
    "satellite": [c for c in FEATURE_COLUMNS if c.startswith("sat_")],
}


def wn_groups(h: int) -> dict[str, list[str]]:
    return {
        "WN temperature change (10 km)": [f"wn_temp_change_{h}"],
        "WN temperature change (5 km)": [f"wn_temp5_change_{h}"],
        "WN roof-to-grid gaps": ["wn_temp_gap_now", "wn_temp5_gap_now", "wn_dew_gap_now"],
        "WN dew point change": [f"wn_dew_change_{h}"],
        "WN cloud": ["wn_cloud_now", f"wn_cloud_change_{h}"],
        "WN sunshine": [f"wn_sun_next_{h}"],
        "WN spread": [f"wn_spread_{h}"],
        "WN wind": [f"wn_wind_{h}"],
        "WN pressure change": [f"wn_mslp_change_{h}"],
        "WN rain": ["wn_rain_3h_mean", "wn_rain_3h_p75", "wn_rain_3h_p90", "wn_imerg_3h_mean"],
        "WN run age": ["wn_run_age_h"],
    }


def check() -> None:
    names = [c for cols in STATION_GROUPS.values() for c in cols]
    missing = set(FEATURE_COLUMNS) - set(names)
    if missing:
        raise SystemExit(f"feature(s) not in any group: {sorted(missing)}")


def permutation(model, test: pd.DataFrame, feats: list[str], groups: dict, score, truth, offset):
    rng = np.random.default_rng(0)
    base = score(truth, model, test[feats], offset)
    out = {}
    for g, cols in groups.items():
        rises = []
        for _ in range(REPEATS):
            shuffled = test[feats].copy()
            perm = rng.permutation(len(shuffled))
            shuffled[cols] = shuffled[cols].to_numpy()[perm]
            rises.append(score(truth, model, shuffled, offset) - base)
        out[g] = float(np.mean(rises)) / base
    return base, out


def mae(truth, model, X, offset):
    return float(np.mean(np.abs(truth - (offset + model.predict(X)))))


def brier(truth, model, X, _):
    p = model.predict_proba(X)[:, 1]
    return float(np.mean((p - truth) ** 2))


def windows(times: pd.Series):
    sel_tr = (times < SELECT_START - GAP).to_numpy()
    sel_te = ((times >= SELECT_START) & (times < SELECT_END)).to_numpy()
    live_tr = (times < LIVE_START - GAP).to_numpy()
    live_te = (times >= LIVE_START).to_numpy()
    return sel_tr, sel_te, live_tr, live_te


def main() -> int:
    check()
    bt.load_dotenv(bt.MODELLING / ".env")
    df = station_features(False)
    df["feature_time"] = pd.to_datetime(df["feature_time"], utc=True).astype("datetime64[ns, UTC]")
    df = add_long_targets(add_targets(df), HORIZONS)
    df = add_wn_features(df, bt.WeatherNext(), HORIZONS)

    targets = [(f"temp +{h}h", h) for h in HORIZONS] + [("rain 3h", 3)]
    per_target = {}
    for label, h in targets:
        groups = {**STATION_GROUPS, **wn_groups(h)}
        feats = FEATURE_COLUMNS + COMMON + per_horizon(h)
        if label.startswith("rain"):
            use = hourly_rain_frame(df)
            tgt, fit, score = rain_target(), fit_classifier, brier
            truth_of = lambda d: d[tgt].to_numpy(int)  # noqa: E731
            offset_of = lambda d: None  # noqa: E731
        else:
            use = df[df[f"target_temp_{h}h"].notna()].reset_index(drop=True)
            tgt, fit, score = f"target_temp_delta_{h}h", fit_regressor, mae
            truth_of = lambda d, h=h: d[f"target_temp_{h}h"].to_numpy(float)  # noqa: E731
            offset_of = lambda d: d["temperature"].to_numpy(float)  # noqa: E731
        sel_tr, sel_te, _, _ = windows(use["feature_time"])
        train, test = use[sel_tr], use[sel_te]
        wn_cols = COMMON + per_horizon(h)
        model = fit(wn_dropout(train, wn_cols), tgt, feats)
        base, imp = permutation(model, test, feats, groups, score, truth_of(test), offset_of(test))
        per_target[label] = {"base": base, "importance": imp}
        top = sorted(imp.items(), key=lambda kv: -kv[1])
        print(f"\n{label}: selection-window error {base:.3f}", flush=True)
        for g, v in top:
            mark = "keep" if v >= KEEP_THRESHOLD else "    "
            print(f"   {mark}  {g:<32} {v:+7.1%}", flush=True)

    # One shared list: keep a group (by name, mapped per horizon) if any target needs it.
    group_names = list(STATION_GROUPS) + list(wn_groups(1))
    keep = [g for g in group_names
            if any(per_target[t]["importance"].get(g, 0) >= KEEP_THRESHOLD for t in per_target)]
    drop = [g for g in group_names if g not in keep]
    print("\nKeep:", ", ".join(keep))
    print("Drop:", ", ".join(drop) or "nothing")

    def slim(h: int) -> list[str]:
        groups = {**STATION_GROUPS, **wn_groups(h)}
        cols = [c for g in keep for c in groups[g]]
        return list(dict.fromkeys(ALWAYS + cols))

    print("\nConfirm on the live period (not used for choosing):")
    print(f"   {'target':<10}{'full':>8}{'slim':>8}{'change':>9}{'features':>12}")
    confirm = {}
    for label, h in targets:
        full = FEATURE_COLUMNS + COMMON + per_horizon(h)
        small = slim(h)
        if label.startswith("rain"):
            use, tgt, fit, score = hourly_rain_frame(df), rain_target(), fit_classifier, brier
            truth_of, offset_of = (lambda d: d[tgt].to_numpy(int)), (lambda d: None)
        else:
            use = df[df[f"target_temp_{h}h"].notna()].reset_index(drop=True)
            tgt, fit, score = f"target_temp_delta_{h}h", fit_regressor, mae
            truth_of = lambda d, h=h: d[f"target_temp_{h}h"].to_numpy(float)  # noqa: E731
            offset_of = lambda d: d["temperature"].to_numpy(float)  # noqa: E731
        _, _, tr, te = windows(use["feature_time"])
        train, test = use[tr], use[te]
        wn_full = [c for c in full if c.startswith("wn_")]
        wn_small = [c for c in small if c.startswith("wn_")]
        m_full = fit(wn_dropout(train, wn_full), tgt, full)
        m_small = fit(wn_dropout(train, wn_small), tgt, small)
        e_full = score(truth_of(test), m_full, test[full], offset_of(test))
        e_small = score(truth_of(test), m_small, test[small], offset_of(test))
        confirm[label] = {"full": e_full, "slim": e_small, "n_full": len(full), "n_slim": len(small)}
        print(f"   {label:<10}{e_full:>8.3f}{e_small:>8.3f}{(e_small / e_full - 1):>+9.1%}"
              f"{len(full):>6} -> {len(small)}", flush=True)

    (DATA / "importance_results.json").write_text(json.dumps(
        {"per_target": per_target, "keep": keep, "drop": drop, "confirm": confirm}, indent=2))
    print("\nSaved data/importance_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
