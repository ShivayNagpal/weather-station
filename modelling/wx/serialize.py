"""Serialize fitted models to a JSON artifact the Edge Function can score.

The artifact carries the feature contract alongside the trees, not just the trees.
Inference must be able to verify that the columns it is about to feed the model are
the columns the model was fitted on -- otherwise a future change to the SQL
function silently reorders the inputs and the model returns confident nonsense
with nothing in any log.

Tree nodes are emitted with short keys because the artifact is fetched on every
Edge Function cold start; verbose LightGBM dumps are several times larger for no
benefit.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV

# Mirrors LightGBM's MissingType enum. The JS scorer must branch on this to match
# LightGBM's traversal exactly -- notably, "Zero" means a literal 0.0 is treated as
# missing, which matters because rain_mm_* is legitimately 0 most of the time.
MISSING_TYPES = {"None": 0, "Zero": 1, "NaN": 2}


def _compact_node(node: dict[str, Any]) -> dict[str, Any]:
    if "split_feature" not in node:
        return {"v": node["leaf_value"]}

    if node["decision_type"] != "<=":
        raise ValueError(
            f"unsupported decision_type {node['decision_type']!r}; the JS scorer "
            "only implements numerical '<=' splits"
        )
    if node["missing_type"] not in MISSING_TYPES:
        raise ValueError(f"unknown missing_type {node['missing_type']!r}")

    return {
        "f": node["split_feature"],
        "t": node["threshold"],
        "m": MISSING_TYPES[node["missing_type"]],
        "dl": bool(node["default_left"]),
        "l": _compact_node(node["left_child"]),
        "r": _compact_node(node["right_child"]),
    }


def compact_booster(
    booster: lgb.Booster, num_iteration: int | None = None
) -> dict[str, Any]:
    """Reduce a LightGBM booster to trees only.

    A raw score is the plain sum of leaf values across trees -- LightGBM folds the
    boost-from-average intercept into the first tree, so there is no separate bias
    term to carry. The parity test is what actually proves this.

    `num_iteration` matters. Early stopping leaves the booster holding
    best_iteration + stopping_rounds trees, but Python's predict() only uses the
    first best_iteration of them. Dumping all of them would make the JS scorer sum
    trees Python never evaluates -- a silent, small, systematic disagreement.
    """
    dump = booster.dump_model(num_iteration=num_iteration or None)
    return {
        "n_features": dump["max_feature_idx"] + 1,
        "objective": dump.get("objective", ""),
        "trees": [_compact_node(t["tree_structure"]) for t in dump["tree_info"]],
    }


def platt_params(calibrated: CalibratedClassifierCV) -> dict[str, float]:
    """Extract the Platt scaling coefficients from a fitted calibrator.

    sklearn applies  p = 1 / (1 + exp(a * t + b)).

    What `t` is matters, and is not obvious: sklearn asks the estimator for
    ["decision_function", "predict_proba"] IN THAT ORDER, and LightGBM 4.x does
    expose decision_function -- so t is the RAW score (log-odds), not the
    probability. Feeding it the probability instead produces confident, wrong,
    error-free output; the parity test is what caught it.

    The choice is recorded in the artifact rather than assumed by the scorer, so a
    future sklearn or LightGBM change flips a field instead of silently changing
    the meaning of the numbers.
    """
    inner = calibrated.calibrated_classifiers_
    if len(inner) != 1:
        raise ValueError(f"expected one calibrated classifier, got {len(inner)}")

    calibrators = getattr(inner[0], "calibrators", None)
    if not calibrators or len(calibrators) != 1:
        raise ValueError("expected a single binary sigmoid calibrator")

    sigmoid = calibrators[0]
    if not hasattr(sigmoid, "a_") or not hasattr(sigmoid, "b_"):
        raise ValueError(
            f"calibrator {type(sigmoid).__name__} is not Platt scaling; "
            "the JS scorer only implements sigmoid calibration"
        )
    return {
        "type": "platt",
        "input": "raw_score",
        "a": float(sigmoid.a_),
        "b": float(sigmoid.b_),
    }


def regression_target(
    model: lgb.LGBMRegressor, horizon_min: int, metrics: dict, features: list[str],
    column: str = "temperature",
) -> dict[str, Any]:
    return {
        "kind": "regression",
        # The model's own input vector, in order. A subset of the artifact's
        # feature contract: each horizon reads only its own WeatherNext columns.
        "features": list(features),
        # Which forecasts column this target fills. Declared here so the Edge
        # Function stays generic instead of inferring it from the target name.
        "column": column,
        # The model predicts a CHANGE. Inference must add it to the current
        # reading; forgetting to would produce forecasts near 0 degC.
        "output": "delta_celsius",
        "add_to_feature": "temperature",
        "horizon_min": horizon_min,
        "trees_used": int(model.best_iteration_ or 0),
        "metrics": metrics,
        "model": compact_booster(model.booster_, model.best_iteration_),
    }


def classification_target(
    calibrated: CalibratedClassifierCV, horizon_min: int, metrics: dict, features: list[str],
    column: str = "rain_prob",
) -> dict[str, Any]:
    inner = calibrated.calibrated_classifiers_[0].estimator
    booster = inner.booster_
    return {
        "kind": "classification",
        "features": list(features),
        "column": column,
        "output": "probability",
        "horizon_min": horizon_min,
        "metrics": metrics,
        "calibration": platt_params(calibrated),
        "model": compact_booster(booster, inner.best_iteration_),
    }
