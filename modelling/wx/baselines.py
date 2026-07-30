"""Baselines the model has to beat to be worth deploying.

A temperature MAE of 1.2 degC sounds good until you learn that predicting "same
as right now" scores 1.4. These exist so every reported number has a reference
point; a model that cannot beat them is not a model, it is a slow lookup.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def persistence(test_df: pd.DataFrame) -> np.ndarray:
    """Tomorrow is like today: predict the current temperature, unchanged.

    Surprisingly strong at short horizons, and the honest floor for any
    temperature model.
    """
    return test_df["temperature"].to_numpy(dtype=float)


def diurnal_climatology(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str
) -> np.ndarray:
    """Current temperature plus the average change seen at this hour of day.

    This is the real bar. Most of the short-horizon signal in temperature is just
    the daily heating/cooling cycle, and this captures it with no learning beyond
    a groupby -- so it is what separates "my model learned the diurnal cycle"
    from "my model learned something".
    """
    train_hours = train_df["feature_time"].dt.tz_convert("UTC").dt.hour
    deltas = train_df[target_col].to_numpy(dtype=float) - train_df[
        "temperature"
    ].to_numpy(dtype=float)

    by_hour = pd.Series(deltas).groupby(train_hours.to_numpy()).mean()
    fallback = float(np.nanmean(deltas))

    test_hours = test_df["feature_time"].dt.tz_convert("UTC").dt.hour
    adjust = test_hours.map(by_hour).fillna(fallback).to_numpy(dtype=float)

    return test_df["temperature"].to_numpy(dtype=float) + adjust


def rain_base_rate(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str
) -> np.ndarray:
    """Always predict the historical rain frequency.

    A constant forecast. Its Brier score is the number the classifier must beat;
    with an imbalanced target, a model can look accurate while being no more
    informative than this.
    """
    p = float(train_df[target_col].astype(float).mean())
    return np.full(len(test_df), p, dtype=float)
