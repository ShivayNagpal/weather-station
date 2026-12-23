"""Target construction.

Unlike features, labels exist only during training -- inference never computes
them -- so defining them in Python is safe. What they DO have to agree with is
the `forecast_accuracy` view, which is how live predictions get scored. Any
change here needs a matching change there, or validation and live metrics will be
measuring different things.
"""

from __future__ import annotations

import pandas as pd

# Temperature is a point prediction: the value AT t+h.
TEMP_HORIZONS_H: tuple[int, ...] = (1, 2, 3, 6, 12, 24)

# Rain is a window prediction: any rain in (t, t+3h].
RAIN_HORIZON_H: int = 3

# Readings land on 5-minute marks, so a target instant either exists or the
# station was down. Matching beyond one interval would silently pair a target
# with a reading from a different weather situation.
MATCH_TOLERANCE = pd.Timedelta("5min")


def _lookup_future(
    df: pd.DataFrame, columns: list[str], offset: pd.Timedelta
) -> pd.DataFrame:
    """For each row at time t, fetch `columns` from the reading nearest t+offset.

    Returns a frame aligned to df's row order, with NaN wherever no reading
    exists within MATCH_TOLERANCE (i.e. the station was offline then).
    """
    right = (
        df[["feature_time", *columns]]
        .rename(columns={"feature_time": "ref_time"})
        .sort_values("ref_time")
    )
    left = pd.DataFrame({
        "feature_time": df["feature_time"],
        "ref_time": df["feature_time"] + offset,
    }).sort_values("ref_time")

    merged = pd.merge_asof(
        left,
        right,
        on="ref_time",
        direction="nearest",
        tolerance=MATCH_TOLERANCE,
    )
    return (
        merged.set_index("feature_time")
        .reindex(df["feature_time"])
        .reset_index(drop=True)[columns]
    )


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Attach target_temp_{h}h and target_rain_{h}h columns."""
    out = df.copy()

    for h in TEMP_HORIZONS_H:
        future = _lookup_future(df, ["temperature"], pd.Timedelta(hours=h))
        out[f"target_temp_{h}h"] = future["temperature"].to_numpy()

        # The model is trained on the CHANGE, not the level. Gradient-boosted
        # trees cannot extrapolate outside their training range: predicting
        # absolute temperature means every forecast is clamped to the highest
        # leaf value seen in training, so a model trained through winter cannot
        # predict a summer afternoon at all. Deltas are stationary, so this
        # problem disappears -- and it puts the model on the same footing as the
        # baselines, which are just "delta = 0" (persistence) and "delta = the
        # mean for this hour" (climatology).
        out[f"target_temp_delta_{h}h"] = (
            future["temperature"].to_numpy() - df["temperature"].to_numpy()
        )

    # The rain window. rain_mm_3h at time t+3h covers the CLOSED interval
    # [t, t+3h], so it includes rain falling at t itself -- which would make the
    # label trivially true whenever it is already raining, flattering the model.
    # Subtracting this instant's own rain gives the open interval (t, t+3h].
    window_col = f"rain_mm_{RAIN_HORIZON_H}h"
    if window_col not in df.columns:
        raise RuntimeError(
            f"RAIN_HORIZON_H={RAIN_HORIZON_H} needs a matching {window_col} "
            "feature in the SQL function"
        )

    future = _lookup_future(df, [window_col], pd.Timedelta(hours=RAIN_HORIZON_H))
    window_mm = future[window_col] - df["rain_mm_now"]

    # Tips are integers scaled by 1.395, so the subtraction can leave float dust.
    target = (window_mm > 1e-9)
    target[future[window_col].isna()] = pd.NA
    out[f"target_rain_{RAIN_HORIZON_H}h"] = target

    return out


def temp_target(h: int) -> str:
    """Absolute temperature at t+h -- used for EVALUATION only."""
    return f"target_temp_{h}h"


def temp_delta_target(h: int) -> str:
    """Change in temperature over h hours -- what the model actually fits."""
    return f"target_temp_delta_{h}h"


def rain_target() -> str:
    return f"target_rain_{RAIN_HORIZON_H}h"
