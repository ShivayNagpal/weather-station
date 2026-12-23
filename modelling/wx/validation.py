"""Time-aware cross-validation.

Do not replace this with KFold. At 5-minute cadence a row's neighbour is nearly
identical, so a random split puts near-duplicates on both sides of the fold and
reports a spectacular score that vanishes in production. Every split here is
chronological: train strictly before test.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

# Must exceed the longest forecast horizon. Without it, the last training rows'
# labels describe weather that falls inside the test period -- the model is
# effectively shown the answers. 48h covers the 24h temperature horizon with room
# to spare, and costs almost nothing at this data volume.
DEFAULT_GAP = pd.Timedelta("48h")

N_SPLITS = 5


def forward_chaining_splits(
    times: pd.Series,
    n_splits: int = N_SPLITS,
    gap: pd.Timedelta = DEFAULT_GAP,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits: train on everything before each test block.

    Fold i trains on [start, test_start - gap) and tests on the i-th equal slice
    of the remaining span. Training data grows each fold, which mirrors how the
    real system behaves as history accumulates.
    """
    times = pd.Series(times).reset_index(drop=True)
    start, end = times.min(), times.max()
    span = (end - start) / (n_splits + 1)

    for i in range(1, n_splits + 1):
        test_start = start + span * i
        test_end = start + span * (i + 1)

        train_mask = (times < (test_start - gap)).to_numpy()
        test_mask = ((times >= test_start) & (times < test_end)).to_numpy()

        if train_mask.sum() < 500 or test_mask.sum() < 50:
            continue
        yield train_mask, test_mask


def describe_split(
    times: pd.Series, train_mask: np.ndarray, test_mask: np.ndarray
) -> str:
    tr, te = times[train_mask], times[test_mask]
    return (
        f"train {tr.min():%Y-%m-%d}..{tr.max():%Y-%m-%d} ({train_mask.sum():>6,}) "
        f"-> test {te.min():%Y-%m-%d}..{te.max():%Y-%m-%d} ({test_mask.sum():>6,})"
    )
