"""Cross-validated evaluation against the baselines.

This is the gate. export.py refuses to publish a target that does not beat its
baselines here, so an unattended weekly retrain cannot quietly ship a regression.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import brier_score_loss, mean_absolute_error

from wx import baselines
from wx.data import RAIN_FEATURES, temperature_features
from wx.labels import rain_target, temp_delta_target, temp_target
from wx.models import fit_classifier, fit_regressor
from wx.validation import describe_split, forward_chaining_splits


def evaluate_temperature(df: pd.DataFrame, horizon: int, verbose: bool = True) -> pd.DataFrame:
    abs_target = temp_target(horizon)
    delta_target = temp_delta_target(horizon)
    usable = df[df[abs_target].notna()].reset_index(drop=True)

    rows = []
    for fold, (train_mask, test_mask) in enumerate(
        forward_chaining_splits(usable["feature_time"]), start=1
    ):
        train_df, test_df = usable[train_mask], usable[test_mask]
        truth = test_df[abs_target].to_numpy(dtype=float)

        if verbose:
            print(f"    fold {fold}: "
                  f"{describe_split(usable['feature_time'], train_mask, test_mask)}",
                  flush=True)

        # Predict the delta, then add it back to the current reading so error is
        # measured in the same absolute space as the baselines.
        features = temperature_features(horizon)
        model = fit_regressor(train_df, delta_target, features)
        predicted = (
            test_df["temperature"].to_numpy(dtype=float)
            + model.predict(test_df[features])
        )

        rows.append({
            "fold": fold,
            "model": mean_absolute_error(truth, predicted),
            "persistence": mean_absolute_error(truth, baselines.persistence(test_df)),
            "climatology": mean_absolute_error(
                truth, baselines.diurnal_climatology(train_df, test_df, abs_target)
            ),
            "n_test": len(test_df),
            "trees": model.best_iteration_,
        })

    return pd.DataFrame(rows)


def evaluate_rain(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    target = rain_target()
    usable = hourly_rain_frame(df)

    rows = []
    for fold, (train_mask, test_mask) in enumerate(
        forward_chaining_splits(usable["feature_time"]), start=1
    ):
        train_df, test_df = usable[train_mask], usable[test_mask]
        truth = test_df[target].to_numpy(dtype=int)

        if verbose:
            print(f"    fold {fold}: "
                  f"{describe_split(usable['feature_time'], train_mask, test_mask)}",
                  flush=True)

        if truth.sum() == 0 or train_df[target].sum() < 20:
            if verbose:
                print("      skipped -- too few rain events in this fold")
            continue

        model = fit_classifier(train_df, target, RAIN_FEATURES)
        probs = model.predict_proba(test_df[RAIN_FEATURES])[:, 1]

        rows.append({
            "fold": fold,
            "model": brier_score_loss(truth, probs),
            "base_rate": brier_score_loss(
                truth, baselines.rain_base_rate(train_df, test_df, target)
            ),
            "observed_rate": truth.mean(),
            "n_test": len(test_df),
        })

    return pd.DataFrame(rows)


def hourly_rain_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for the rain classifier: hourly, with a non-null label.

    Subsampled to the top of each hour rather than aggregated. At 5-minute cadence
    only ~1.6% of rows have a tip, too sparse to classify against; hourly rows give
    a workable positive rate. Subsampling rather than averaging keeps every
    feature's meaning identical to what inference computes for a single instant.
    """
    target = rain_target()
    hourly = df[df["feature_time"].dt.minute == 0]
    usable = hourly[hourly[target].notna()].reset_index(drop=True)
    usable[target] = usable[target].astype(bool).astype(int)
    return usable


def report(
    name: str, results: pd.DataFrame, baseline_cols: list[str], unit: str
) -> tuple[bool, dict]:
    """Print the comparison and return (beat_every_baseline, scores)."""
    if results.empty:
        print(f"  {name}: no usable folds")
        return False, {}

    model_score = float(results["model"].mean())
    print(f"\n  {name}")
    print(f"    {'model':<16} {model_score:>8.4f} {unit}")

    scores = {"model": model_score}
    beats_all = True
    for col in baseline_cols:
        score = float(results[col].mean())
        scores[col] = score
        skill = (1 - model_score / score) * 100 if score else float("nan")
        scores[f"skill_vs_{col}"] = skill
        if model_score >= score:
            beats_all = False
        verdict = "beats" if model_score < score else "LOSES TO"
        print(f"    {col:<16} {score:>8.4f} {unit}   ({verdict}, {skill:+.1f}% skill)")

    return beats_all, scores
