#!/usr/bin/env python3
"""Evaluate the forecast models against their baselines.

This script deliberately does not export anything. Its only job is to answer:
does a learned model beat the trivial baselines? Use export.py to publish.

Usage:
    pip install -r requirements.txt
    cp .env.example .env    # fill in SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY
    python train.py
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from wx.data import CONTRACT_COLUMNS, HISTORY_START, drop_warmup, fetch_features
from wx.evaluate import evaluate_rain, evaluate_temperature, report
from wx.labels import RAIN_HORIZON_H, TEMP_HORIZONS_H, add_targets


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", default=HISTORY_START,
                        help="earliest reading to train on")
    args = parser.parse_args()

    load_dotenv()

    print(f"Fetching features from {args.since} ...")
    df = fetch_features(args.since)
    print(f"  {len(df):,} rows, {len(CONTRACT_COLUMNS)} feature columns")
    print(f"  {df['feature_time'].min():%Y-%m-%d} .. {df['feature_time'].max():%Y-%m-%d}")

    df = drop_warmup(df)
    print(f"  {len(df):,} rows after dropping the truncated-window warmup period")

    df = add_targets(df)

    verdicts = {}

    print("\n" + "=" * 72)
    print("TEMPERATURE")
    print("=" * 72)
    for horizon in TEMP_HORIZONS_H:
        print(f"\n  +{horizon}h:")
        results = evaluate_temperature(df, horizon)
        verdicts[f"temp_{horizon}h"], _ = report(
            f"+{horizon}h temperature", results,
            ["persistence", "climatology"], "degC MAE",
        )

    print("\n" + "=" * 72)
    print(f"RAIN (any rain within {RAIN_HORIZON_H}h)")
    print("=" * 72)
    rain_results = evaluate_rain(df)
    if not rain_results.empty:
        print(f"\n  observed rain rate: {rain_results['observed_rate'].mean():.1%}")
    verdicts["rain"], _ = report(
        f"rain within {RAIN_HORIZON_H}h", rain_results, ["base_rate"], "Brier",
    )

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    for target, beat in verdicts.items():
        print(f"  {target:<12} "
              f"{'worth deploying' if beat else 'NO BETTER THAN BASELINE'}")

    if not any(verdicts.values()):
        print("\nNothing beat its baseline. Do not export a model.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
