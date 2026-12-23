"""Model configuration and fitting.

Shared by train.py (evaluate) and export.py (publish) so the model that gets
gated is configured identically to the model that ships. If these two diverged,
the validation numbers would describe a model you never deployed.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

# LightGBM 4.7 renamed eval_set; the old form still works, just noisily.
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

REGRESSOR_PARAMS = dict(
    n_estimators=3000,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)

CLASSIFIER_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=60,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    # Deliberately NOT using scale_pos_weight / is_unbalance. Reweighting the
    # classes distorts predicted probabilities, and a probability is exactly what
    # the website displays. Train unweighted, then calibrate.
)


# Share of training rows whose satellite features are blanked.
#
# Without this, LightGBM sees no missing satellite values in training and learns
# splits with missing_type "None". The scorer then does what LightGBM does for
# such splits -- treats a NaN as 0 -- and a brightness temperature of 0 K reads as
# the coldest storm top imaginable. A dead satellite feed would make the model
# forecast heavy rain. Blanking a fraction of rows teaches every satellite split
# a NaN branch, so a missing feed degrades to station-only behaviour instead.
SATELLITE_DROPOUT = 0.10
DROPOUT_SEED = 0


def satellite_dropout(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    from wx.data import SATELLITE_COLUMNS

    cols = [c for c in SATELLITE_COLUMNS if c in features]
    if not cols:
        return df
    out = df.copy()
    blank = np.random.default_rng(DROPOUT_SEED).random(len(out)) < SATELLITE_DROPOUT
    out.loc[blank, cols] = np.nan
    return out


# Same idea for WeatherNext: a dead ingest (or a run Earth Engine is late with)
# leaves every wn_* column NULL, and the model must fall back to the station
# rather than read NULL as 0. A separate seed, so the two feeds are blanked
# independently and the model also sees each one missing alone.
WEATHERNEXT_DROPOUT = 0.10
WEATHERNEXT_DROPOUT_SEED = 1


def weathernext_dropout(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    cols = [c for c in features if c.startswith("wn_")]
    if not cols:
        return df
    out = df.copy()
    blank = np.random.default_rng(WEATHERNEXT_DROPOUT_SEED).random(len(out)) < WEATHERNEXT_DROPOUT
    out.loc[blank, cols] = np.nan
    return out


def fit_regressor(
    train_df: pd.DataFrame, target: str, features: list[str]
) -> lgb.LGBMRegressor:
    """Fit with early stopping on a chronological tail of the training data."""
    train_df = weathernext_dropout(satellite_dropout(train_df, features), features)
    cut = int(len(train_df) * 0.9)
    fit_part, stop_part = train_df.iloc[:cut], train_df.iloc[cut:]

    model = lgb.LGBMRegressor(**REGRESSOR_PARAMS)
    model.fit(
        fit_part[features],
        fit_part[target],
        eval_set=[(stop_part[features], stop_part[target])],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def fit_classifier(
    train_df: pd.DataFrame, target: str, features: list[str]
) -> CalibratedClassifierCV:
    """Fit, early-stop, then calibrate -- each on a separate chronological block.

    Three-way split so no block does double duty: reusing the early-stopping rows
    for calibration would tune the probabilities against data the tree count was
    already selected on.

    Platt scaling (sigmoid) rather than isotonic: the calibration block is only a
    few hundred rows here, where isotonic overfits.
    """
    train_df = weathernext_dropout(satellite_dropout(train_df, features), features)
    n = len(train_df)
    fit_part = train_df.iloc[: int(n * 0.75)]
    stop_part = train_df.iloc[int(n * 0.75) : int(n * 0.87)]
    cal_part = train_df.iloc[int(n * 0.87) :]

    clf = lgb.LGBMClassifier(**CLASSIFIER_PARAMS)
    clf.fit(
        fit_part[features],
        fit_part[target],
        eval_set=[(stop_part[features], stop_part[target])],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    calibrated = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid")
    calibrated.fit(cal_part[features], cal_part[target])
    return calibrated
