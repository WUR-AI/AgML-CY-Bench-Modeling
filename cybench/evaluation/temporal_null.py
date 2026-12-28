"""Permutation null for the median within-region temporal correlation.

The observed statistic is the temporal score in ``compute_report_metrics``:
the median, across regions, of the Pearson correlation between observed and
predicted yields over the walk-forward test years in that region. Regions with
fewer than ``MIN_SLICE_YEARS`` complete years are omitted. When several seeds
are available, the published country score is the mean of the per-seed medians;
the null uses that same average, with predictions shuffled independently inside
each region and each seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
import pandas as pd

from cybench.config import KEY_LOC, KEY_TARGET
from cybench.evaluation.aggregated_metrics import (
    MIN_SLICE_YEARS,
    _regional_r_values,
)

DEFAULT_N_PERM = 10_000
DEFAULT_SEED = 0


def median_temporal_r(
    df: pd.DataFrame,
    target_col: str = KEY_TARGET,
    model_col: str = "preds",
    *,
    loc_col: str = KEY_LOC,
    min_years: int = MIN_SLICE_YEARS,
) -> float:
    """Median per-region Pearson r, identical to the temporal view.

    Drops rows with a missing target or prediction first, matching
    ``compute_report_metrics``.
    """
    complete = df[target_col].notna() & df[model_col].notna()
    work = df.loc[complete]
    pairs = _regional_r_values(
        work,
        target_col,
        model_col,
        loc_col=loc_col,
        min_years=min_years,
    )
    if not pairs:
        return float("nan")
    return float(np.nanmedian([r for r, _ in pairs]))


def _region_series(
    df: pd.DataFrame,
    target_col: str,
    model_col: str,
    *,
    loc_col: str,
    min_years: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Observed and predicted series in the same order as ``_regional_r_values``."""
    complete = df[target_col].notna() & df[model_col].notna()
    work = df.loc[complete]
    series: list[tuple[np.ndarray, np.ndarray]] = []
    for _, loc_df in work.groupby(loc_col):
        if len(loc_df) < min_years:
            continue
        series.append(
            (
                loc_df[target_col].to_numpy(dtype=float, copy=True),
                loc_df[model_col].to_numpy(dtype=float, copy=True),
            )
        )
    return series


def _pearson_against_permutations(y: np.ndarray, yhat_perm: np.ndarray) -> np.ndarray:
    """Pearson r of fixed ``y`` against each row of ``yhat_perm`` (shape ``(B, n)``).

    Matches ``np.corrcoef`` on each row: the degrees-of-freedom terms cancel, and
    a zero-variance series yields NaN.
    """
    y_center = y - y.mean()
    y_ss = float(np.dot(y_center, y_center))
    yhat_center = yhat_perm - yhat_perm.mean(axis=1, keepdims=True)
    yhat_ss = np.einsum("ij,ij->i", yhat_center, yhat_center)
    numer = yhat_center @ y_center
    denom = np.sqrt(y_ss * yhat_ss)
    out = np.full(yhat_perm.shape[0], np.nan, dtype=float)
    np.divide(numer, denom, out=out, where=denom > 0)
    return out


# 8! = 40,320. Walk-forward test series are much shorter (typically 5 years),
# so every within-region shuffle can be drawn from the full permutation set.
_MAX_ENUMERATED_LENGTH = 8
_PERM_INDEX: dict[int, np.ndarray] = {}


def _permutation_index(n: int) -> np.ndarray:
    cached = _PERM_INDEX.get(n)
    if cached is None:
        cached = np.asarray(list(permutations(range(n))), dtype=np.intp)
        _PERM_INDEX[n] = cached
    return cached


def _pearson_batch(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """Pearson r for ``y`` of shape ``(R, n)`` against ``yhat`` of shape ``(R, B, n)``."""
    y_center = y - y.mean(axis=1, keepdims=True)
    y_ss = np.einsum("ij,ij->i", y_center, y_center)
    yhat_center = yhat - yhat.mean(axis=2, keepdims=True)
    yhat_ss = np.einsum("ijk,ijk->ij", yhat_center, yhat_center)
    numer = np.einsum("ijk,ik->ij", yhat_center, y_center)
    denom = np.sqrt(y_ss[:, None] * yhat_ss)
    out = np.full(numer.shape, np.nan, dtype=float)
    np.divide(numer, denom, out=out, where=denom > 0)
    return out


def _null_one_frame(
    series: list[tuple[np.ndarray, np.ndarray]],
    *,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray]:
    """Observed median r and ``n_perm`` null medians for one prediction frame.

    Series that share a length are shuffled together. For short series the null
    draws an index into the complete set of permutations, which is a uniform
    within-region shuffle. Longer series use an argsort of random keys.
    """
    if not series:
        return float("nan"), np.full(n_perm, np.nan)
    observed_rows = np.empty(len(series), dtype=float)
    null = np.empty((len(series), n_perm), dtype=float)
    by_length: dict[int, list[int]] = {}
    for i, (y, _) in enumerate(series):
        by_length.setdefault(int(y.shape[0]), []).append(i)

    for n, rows in by_length.items():
        y = np.stack([series[i][0] for i in rows])
        yhat = np.stack([series[i][1] for i in rows])
        observed_rows[rows] = _pearson_batch(y, yhat[:, None, :])[:, 0]
        if n <= _MAX_ENUMERATED_LENGTH:
            perms = _permutation_index(n)
            all_r = _pearson_batch(y, yhat[:, perms])
            draw = rng.integers(0, perms.shape[0], size=(len(rows), n_perm))
            null[rows] = np.take_along_axis(all_r, draw, axis=1)
            continue
        for row, (y_i, yhat_i) in zip(rows, zip(y, yhat)):
            order = np.argsort(rng.random((n_perm, n)), axis=1)
            null[row] = _pearson_against_permutations(y_i, yhat_i[order])
    return float(np.nanmedian(observed_rows)), np.nanmedian(null, axis=0)


@dataclass(frozen=True)
class TemporalNullResult:
    """Null distribution of the (seed-averaged) median temporal correlation."""

    observed: float
    null: np.ndarray
    n_perm: int
    seed: int
    n_seeds: int

    @property
    def null_median(self) -> float:
        return float(np.nanmedian(self.null))

    def quantile(self, q: float) -> float:
        return float(np.nanquantile(self.null, q))

    @property
    def p_value(self) -> float:
        """One-sided p: share of null draws at least as large as the observed value."""
        if not np.isfinite(self.observed) or not np.isfinite(self.null).any():
            return float("nan")
        n_ge = int(np.sum(self.null >= self.observed))
        return (1.0 + n_ge) / (self.n_perm + 1.0)


def permutation_null_temporal_r(
    frames: list[pd.DataFrame] | pd.DataFrame,
    target_col: str = KEY_TARGET,
    model_col: str = "preds",
    *,
    loc_col: str = KEY_LOC,
    min_years: int = MIN_SLICE_YEARS,
    n_perm: int = DEFAULT_N_PERM,
    seed: int = DEFAULT_SEED,
    rng: np.random.Generator | None = None,
) -> TemporalNullResult:
    """Within-region permutation null for the median temporal correlation.

    Predictions are shuffled independently inside each region. Observed yields
    stay in place, and predictions are never shuffled across regions. With
    several frames (one per seed), each null draw averages the per-seed median
    correlations, which is the published country-level temporal score.
    """
    if isinstance(frames, pd.DataFrame):
        frame_list = [frames]
    else:
        frame_list = list(frames)
    if not frame_list:
        raise ValueError("At least one prediction frame is required")
    generator = rng if rng is not None else np.random.default_rng(seed)

    observed_parts: list[float] = []
    null_acc = np.zeros(n_perm, dtype=float)
    for frame in frame_list:
        reference = median_temporal_r(
            frame,
            target_col,
            model_col,
            loc_col=loc_col,
            min_years=min_years,
        )
        series = _region_series(
            frame,
            target_col,
            model_col,
            loc_col=loc_col,
            min_years=min_years,
        )
        vector_observed, null = _null_one_frame(series, n_perm=n_perm, rng=generator)
        if np.isfinite(reference) or np.isfinite(vector_observed):
            if not np.isclose(vector_observed, reference, rtol=0.0, atol=1e-10, equal_nan=True):
                raise RuntimeError(
                    "Unpermuted temporal r does not match the existing metric: "
                    f"vectorized={vector_observed}, existing={reference}"
                )
        observed_parts.append(reference)
        null_acc += null

    n_seeds = len(frame_list)
    return TemporalNullResult(
        observed=float(np.nanmean(observed_parts)),
        null=null_acc / n_seeds,
        n_perm=n_perm,
        seed=seed,
        n_seeds=n_seeds,
    )
