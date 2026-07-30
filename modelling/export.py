#!/usr/bin/env python3
"""Gate, retrain on all history, and publish a model artifact.

Order matters here. Cross-validated evaluation runs FIRST and per-target: a target
that fails to beat its baselines is dropped from the artifact entirely. That gate
is the whole reason an unattended weekly retrain is safe to leave running -- without
it, a bad week of data could quietly ship a model worse than "same as right now".

Only after gating are the final models refit on the complete history, since a
shipped model should see every row available.

Usage:
    python export.py                 # evaluate, gate, write artifact locally
    python export.py --upload        # also publish to Supabase Storage
    python export.py --skip-gate     # refit + export without gating (debug only)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from wx.data import FEATURE_COLUMNS, HISTORY_START, MIN_WARMUP, drop_warmup, fetch_features
from wx.evaluate import evaluate_rain, evaluate_temperature, hourly_rain_frame, report
from wx.labels import (
    MATCH_TOLERANCE,
    RAIN_HORIZON_H,
    TEMP_HORIZONS_H,
    add_targets,
    rain_target,
    temp_delta_target,
)
from wx.models import fit_classifier, fit_regressor
from wx.serialize import classification_target, regression_target

ARTIFACTS = Path(__file__).parent / "artifacts"
BUCKET = "models"

# Number of recent rows sampled into the parity fixture. The JS scorer in the Edge
# Function must reproduce these Python predictions exactly, or the artifact is not
# safe to deploy.
PARITY_ROWS = 200


def model_version() -> str:
    """Date plus git SHA: sortable, and traceable back to the exact code."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return f"{stamp}-{sha}"
    except (subprocess.CalledProcessError, FileNotFoundError):
        # No commits yet, or git unavailable in the runner.
        return f"{stamp}-nogit"


def upload(path: Path, version: str) -> None:
    """Publish to Supabase Storage under both a versioned and a latest name."""
    import requests

    url = os.environ["SUPABASE_URL"].rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not key:
        raise RuntimeError(
            "SUPABASE_SERVICE_ROLE_KEY is required to upload "
            "(Storage writes cannot use the anon key)"
        )

    body = path.read_bytes()
    for name in (f"model-{version}.json", "model-latest.json"):
        response = requests.post(
            f"{url}/storage/v1/object/{BUCKET}/{name}",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                # Overwrite model-latest.json; the versioned copy is immutable but
                # upsert keeps a re-run idempotent.
                "x-upsert": "true",
            },
            data=body,
            timeout=120,
        )
        response.raise_for_status()
        print(f"  uploaded {BUCKET}/{name} ({len(body) / 1024:.0f} KiB)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", default=HISTORY_START)
    parser.add_argument("--upload", action="store_true",
                        help="publish the artifact to Supabase Storage")
    parser.add_argument("--skip-gate", action="store_true",
                        help="export without checking baselines (debug only)")
    args = parser.parse_args()

    load_dotenv()
    version = model_version()

    print(f"Fetching features from {args.since} ...")
    df = drop_warmup(fetch_features(args.since))
    df = add_targets(df)
    print(f"  {len(df):,} rows, {len(FEATURE_COLUMNS)} features")

    targets: dict[str, dict] = {}

    print("\n" + "=" * 72)
    print("GATE: cross-validated skill vs baselines")
    print("=" * 72)

    for horizon in TEMP_HORIZONS_H:
        name = f"temp_{horizon}h"
        print(f"\n  +{horizon}h temperature:")
        passed, scores = report(
            name,
            evaluate_temperature(df, horizon, verbose=False),
            ["persistence", "climatology"],
            "degC MAE",
        )
        if not passed and not args.skip_gate:
            print(f"    -> DROPPED from artifact")
            continue

        delta = temp_delta_target(horizon)
        usable = df[df[delta].notna()].reset_index(drop=True)
        model = fit_regressor(usable, delta, FEATURE_COLUMNS)
        targets[name] = regression_target(model, horizon * 60, scores)
        _refit_cache[name] = model
        print(f"    -> included ({model.best_iteration_} trees, "
              f"refit on {len(usable):,} rows)")

    print(f"\n  rain within {RAIN_HORIZON_H}h:")
    passed, scores = report(
        "rain", evaluate_rain(df, verbose=False), ["base_rate"], "Brier"
    )
    if passed or args.skip_gate:
        usable = hourly_rain_frame(df)
        clf = fit_classifier(usable, rain_target(), FEATURE_COLUMNS)
        targets[f"rain_{RAIN_HORIZON_H}h"] = classification_target(
            clf, RAIN_HORIZON_H * 60, scores
        )
        _refit_cache[f"rain_{RAIN_HORIZON_H}h"] = clf
        print(f"    -> included (refit on {len(usable):,} hourly rows)")
    else:
        print("    -> DROPPED from artifact")

    if not targets:
        print("\nNo target beat its baseline. Nothing published.")
        return 1

    artifact = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "trained_through": df["feature_time"].max().isoformat(),
        "training_rows": int(len(df)),
        # Inference MUST verify this against the columns it fetched. The order is
        # the model's input vector order, not documentation.
        "feature_contract": {
            "sql_function": "weather_features",
            "columns": FEATURE_COLUMNS,
            "min_warmup_hours": int(MIN_WARMUP.total_seconds() // 3600),
            "match_tolerance_min": int(MATCH_TOLERANCE.total_seconds() // 60),
        },
        "targets": targets,
    }

    ARTIFACTS.mkdir(exist_ok=True)
    out = ARTIFACTS / "model-latest.json"
    out.write_text(json.dumps(artifact, separators=(",", ":")))
    size_kib = out.stat().st_size / 1024
    print(f"\nWrote {out} ({size_kib:.0f} KiB, version {version})")

    write_parity_fixture(df, targets)

    if args.upload:
        print("\nPublishing to Supabase Storage ...")
        upload(out, version)

    return 0


def write_parity_fixture(df: pd.DataFrame, targets: dict[str, dict]) -> None:
    """Record Python predictions on real rows for the JS scorer to reproduce.

    Without this there is no way to know the Deno scorer walks the trees the same
    way LightGBM does -- and a subtly wrong traversal produces plausible numbers,
    not errors.
    """
    sample = df.tail(PARITY_ROWS)
    rows = sample[FEATURE_COLUMNS].where(pd.notna(sample[FEATURE_COLUMNS]), None)

    fixture = {
        "columns": FEATURE_COLUMNS,
        "rows": rows.to_dict(orient="records"),
        "expected": {},
    }

    # Re-derive predictions from the SAME fitted objects that were serialized, so
    # a mismatch can only mean the JS traversal differs.
    for name, spec in targets.items():
        if spec["kind"] == "regression":
            booster = _refit_cache[name].booster_
            fixture["expected"][name] = [
                float(v) for v in booster.predict(sample[FEATURE_COLUMNS])
            ]
        else:
            calibrated = _refit_cache[name]
            fixture["expected"][name] = [
                float(v)
                for v in calibrated.predict_proba(sample[FEATURE_COLUMNS])[:, 1]
            ]

    path = ARTIFACTS / "parity_fixture.json"
    path.write_text(json.dumps(fixture, separators=(",", ":")))
    print(f"Wrote {path} ({PARITY_ROWS} rows x {len(fixture['expected'])} targets)")


# Fitted objects are stashed here so the parity fixture can be generated from the
# exact same estimators that were serialized, rather than refitting.
_refit_cache: dict[str, object] = {}


if __name__ == "__main__":
    sys.exit(main())
