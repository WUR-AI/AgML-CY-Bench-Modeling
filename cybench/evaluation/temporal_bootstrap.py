"""Year-cluster Bayesian bootstrap for the median temporal correlation.

The published country score is the mean, over seeds, of the median within-region
Pearson correlation (``temporal.r_typical_region``). Each replicate draws one
weight vector on the test years from a Dirichlet(1, …, 1) distribution and
recomputes that score with those weights. Weights are shared across regions and
seeds, because a test year is a common shock. A region that lacks a year drops
that year and renormalizes the remaining weights:

    w_tilde[r, t] = w[t] * I[r, t] / sum_s w[s] * I[r, s]

where I[r, t] is 1 when both the observed yield and the prediction are present.
Regions with fewer than ``MIN_SLICE_YEARS`` observed years stay out, matching
``compute_report_metrics``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.evaluation.aggregated_metrics import MIN_SLICE_YEARS
from cybench.evaluation.temporal_null import median_temporal_r

DEFAULT_N_BOOT = 2_000
DEFAULT_SEED = 0


@dataclass(frozen=True)
class TemporalBootstrapResult:
    """Percentile interval for the seed-averaged median temporal correlation."""

    observed: float
    replicates: np.ndarray
    n_boot: int
    seed: int
    n_seeds: int
    years: np.ndarray

    def quantile(self, q: float) -> float:
        finite = self.replicates[np.isfinite(self.replicates)]
        if finite.size == 0:
            return float("nan")
        return float(np.quantile(finite, q))

    @property
    def ci_low(self) -> float:
        return self.quantile(0.025)

    @property
    def ci_high(self) -> float:
        return self.quantile(0.975)


def _complete_rows(
    df: pd.DataFrame,
    target_col: str,
    model_col: str,
) -> pd.DataFrame:
    complete = df[target_col].notna() & df[model_col].notna()
    return df.loc[complete]


def _test_years(
    frames: list[pd.DataFrame],
    target_col: str,
    model_col: str,
    year_col: str,
) -> np.ndarray:
    years: set[int] = set()
    for frame in frames:
        work = _complete_rows(frame, target_col, model_col)
        years.update(int(year) for year in work[year_col].unique())
    return np.array(sorted(years), dtype=int)


def _region_panel(
    df: pd.DataFrame,
    years: np.ndarray,
    target_col: str,
    model_col: str,
    *,
    loc_col: str,
    year_col: str,
    min_years: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Yield, prediction, and presence arrays shaped ``(R, T)`` for one seed.

    Regions with fewer than ``min_years`` complete rows are omitted. Duplicate
    location-year rows are rejected: the weighted correlation is defined on one
    pair per year.
    """
    work = _complete_rows(df, target_col, model_col)
    year_pos = {int(year): i for i, year in enumerate(years)}
    n_years = len(years)
    observed: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    present: list[np.ndarray] = []
    for _, loc_df in work.groupby(loc_col):
        if len(loc_df) < min_years:
            continue
        if bool(loc_df[year_col].duplicated().any()):
            loc = loc_df[loc_col].iloc[0]
            raise ValueError(f"Duplicate years for location {loc}")
        y = np.zeros(n_years, dtype=float)
        yhat = np.zeros(n_years, dtype=float)
        mask = np.zeros(n_years, dtype=bool)
        for year, y_i, yhat_i in zip(
            loc_df[year_col].to_numpy(),
            loc_df[target_col].to_numpy(dtype=float),
            loc_df[model_col].to_numpy(dtype=float),
        ):
            pos = year_pos.get(int(year))
            if pos is None:
                continue
            y[pos] = float(y_i)
            yhat[pos] = float(yhat_i)
            mask[pos] = True
        if int(mask.sum()) < min_years:
            continue
        observed.append(y)
        predicted.append(yhat)
        present.append(mask)
    if not observed:
        return None
    return np.stack(observed), np.stack(predicted), np.stack(present)


def _weighted_region_correlations(
    y: np.ndarray,
    yhat: np.ndarray,
    mask: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Weighted Pearson r for every region and every weight row.

    ``y`` and ``yhat`` have shape ``(R, T)``. Entries where ``mask`` is false
    are ignored. ``weights`` has shape ``(T,)`` or ``(B, T)`` and need not
    already be normalized inside each region. Returns shape ``(B, R)``.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        w = w[None, :]
    mask_f = mask.astype(float)
    w_obs = w[:, None, :] * mask_f[None, :, :]
    w_sum = w_obs.sum(axis=2, keepdims=True)
    w_tilde = np.divide(w_obs, w_sum, out=np.zeros_like(w_obs), where=w_sum > 0)
    y_obs = y[None, :, :]
    yhat_obs = yhat[None, :, :]
    mean_y = (w_tilde * y_obs).sum(axis=2)
    mean_yhat = (w_tilde * yhat_obs).sum(axis=2)
    dy = y_obs - mean_y[:, :, None]
    dhat = yhat_obs - mean_yhat[:, :, None]
    numer = (w_tilde * dy * dhat).sum(axis=2)
    var_y = (w_tilde * dy * dy).sum(axis=2)
    var_yhat = (w_tilde * dhat * dhat).sum(axis=2)
    denom = np.sqrt(var_y * var_yhat)
    out = np.full(numer.shape, np.nan, dtype=float)
    np.divide(numer, denom, out=out, where=denom > 0)
    # A constant series has no weighted correlation. The published metric still
    # uses np.corrcoef, which in NumPy 2.5 returns ~0 for a non-zero constant
    # and NaN for an all-zero series. Copy that value so equal weights match.
    constant = _constant_on_mask(y, mask) | _constant_on_mask(yhat, mask)
    for i in np.flatnonzero(constant):
        observed = y[i, mask[i]]
        predicted = yhat[i, mask[i]]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, i] = float(np.corrcoef(observed, predicted)[0, 1])
    return out


def _constant_on_mask(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """True where every observed entry in a row is the same value."""
    filled = np.where(mask, values, np.nan)
    return np.nanmax(filled, axis=1) == np.nanmin(filled, axis=1)


def _seed_averaged_replicates(
    panels: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None],
    weights: np.ndarray,
) -> np.ndarray:
    """Mean across seeds of the median regional correlation. Shape ``(B,)``."""
    n_boot = int(weights.shape[0])
    accum = np.zeros(n_boot, dtype=float)
    counts = np.zeros(n_boot, dtype=float)
    for panel in panels:
        if panel is None:
            continue
        seed_scores = _median_over_regions(
            _weighted_region_correlations(*panel, weights)
        )
        finite = np.isfinite(seed_scores)
        accum[finite] += seed_scores[finite]
        counts[finite] += 1.0
    replicates = np.full(n_boot, np.nan, dtype=float)
    np.divide(accum, counts, out=replicates, where=counts > 0)
    return replicates


def _median_over_regions(correlations: np.ndarray) -> np.ndarray:
    """Median across regions, skipping undefined correlations. Shape ``(B,)``."""
    finite = np.isfinite(correlations)
    out = np.full(correlations.shape[0], np.nan, dtype=float)
    for i, row_finite in enumerate(finite):
        if row_finite.any():
            out[i] = float(np.median(correlations[i, row_finite]))
    return out


def temporal_r_given_year_weights(
    frames: list[pd.DataFrame] | pd.DataFrame,
    weights: np.ndarray,
    target_col: str = KEY_TARGET,
    model_col: str = "preds",
    *,
    loc_col: str = KEY_LOC,
    year_col: str = KEY_YEAR,
    min_years: int = MIN_SLICE_YEARS,
    years: np.ndarray | None = None,
) -> float:
    """Seed-averaged median regional correlation for one year-weight vector.

    ``weights`` aligns with ``years`` when that argument is set, and otherwise
    with the sorted test years present in ``frames``.
    """
    if isinstance(frames, pd.DataFrame):
        frame_list = [frames]
    else:
        frame_list = list(frames)
    if not frame_list:
        raise ValueError("At least one prediction frame is required")
    year_index = (
        np.asarray(years, dtype=int)
        if years is not None
        else _test_years(frame_list, target_col, model_col, year_col)
    )
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(year_index),):
        raise ValueError(
            f"Expected {len(year_index)} year weights, got shape {w.shape}"
        )
    seed_scores: list[float] = []
    for frame in frame_list:
        panel = _region_panel(
            frame,
            year_index,
            target_col,
            model_col,
            loc_col=loc_col,
            year_col=year_col,
            min_years=min_years,
        )
        if panel is None:
            seed_scores.append(float("nan"))
            continue
        correlations = _weighted_region_correlations(*panel, w)
        seed_scores.append(float(_median_over_regions(correlations)[0]))
    return float(np.nanmean(seed_scores))


def bayesian_bootstrap_temporal_r(
    frames: list[pd.DataFrame] | pd.DataFrame,
    target_col: str = KEY_TARGET,
    model_col: str = "preds",
    *,
    loc_col: str = KEY_LOC,
    year_col: str = KEY_YEAR,
    min_years: int = MIN_SLICE_YEARS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    rng: np.random.Generator | None = None,
) -> TemporalBootstrapResult:
    """Bayesian bootstrap of the published temporal score.

    One Dirichlet weight vector is drawn per replicate and applied to every
    region and every seed. The replicate is the mean across seeds of the median
    within-region weighted correlation.
    """
    if isinstance(frames, pd.DataFrame):
        frame_list = [frames]
    else:
        frame_list = list(frames)
    if not frame_list:
        raise ValueError("At least one prediction frame is required")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    generator = rng if rng is not None else np.random.default_rng(seed)
    years = _test_years(frame_list, target_col, model_col, year_col)
    observed = float(
        np.nanmean(
            [
                median_temporal_r(
                    frame,
                    target_col,
                    model_col,
                    loc_col=loc_col,
                    min_years=min_years,
                )
                for frame in frame_list
            ]
        )
    )
    if len(years) < 2:
        return TemporalBootstrapResult(
            observed=observed,
            replicates=np.full(n_boot, np.nan),
            n_boot=n_boot,
            seed=seed,
            n_seeds=len(frame_list),
            years=years,
        )

    uniform = np.full(len(years), 1.0 / len(years))
    uniform_score = temporal_r_given_year_weights(
        frame_list,
        uniform,
        target_col,
        model_col,
        loc_col=loc_col,
        year_col=year_col,
        min_years=min_years,
        years=years,
    )
    if not np.isclose(uniform_score, observed, rtol=0.0, atol=1e-8, equal_nan=True):
        raise RuntimeError(
            "Equal year weights do not reproduce the temporal score: "
            f"weighted={uniform_score}, existing={observed}"
        )

    panels: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [
        _region_panel(
            frame,
            years,
            target_col,
            model_col,
            loc_col=loc_col,
            year_col=year_col,
            min_years=min_years,
        )
        for frame in frame_list
    ]
    weights = generator.dirichlet(np.ones(len(years)), size=n_boot)
    replicates = _seed_averaged_replicates(panels, weights)
    return TemporalBootstrapResult(
        observed=observed,
        replicates=replicates,
        n_boot=n_boot,
        seed=seed,
        n_seeds=len(frame_list),
        years=years,
    )


def _as_frame_list(frames: list[pd.DataFrame] | pd.DataFrame) -> list[pd.DataFrame]:
    if isinstance(frames, pd.DataFrame):
        return [frames]
    return list(frames)


def _observed_temporal_r(
    frames: list[pd.DataFrame],
    target_col: str,
    model_col: str,
    *,
    loc_col: str,
    min_years: int,
) -> float:
    return float(
        np.nanmean(
            [
                median_temporal_r(
                    frame,
                    target_col,
                    model_col,
                    loc_col=loc_col,
                    min_years=min_years,
                )
                for frame in frames
            ]
        )
    )


def bayesian_bootstrap_paired_models(
    model_frames: Mapping[str, list[pd.DataFrame] | pd.DataFrame],
    target_col: str = KEY_TARGET,
    model_col: str = "preds",
    *,
    loc_col: str = KEY_LOC,
    year_col: str = KEY_YEAR,
    min_years: int = MIN_SLICE_YEARS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    rng: np.random.Generator | None = None,
) -> dict[str, TemporalBootstrapResult]:
    """Bootstrap several models with one shared draw of year weights.

    The Dirichlet weights are drawn once, on the union of test years, and
    applied to every model. A model that lacks a year drops it and renormalizes.
    Replicate ``b`` is therefore the same year reweighting for every model, so
    differences of those replicates are paired.
    """
    if not model_frames:
        raise ValueError("At least one model is required")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    prepared = {
        name: _as_frame_list(frames) for name, frames in model_frames.items()
    }
    for name, frames in prepared.items():
        if not frames:
            raise ValueError(f"Model {name} has no prediction frames")

    years_present: set[int] = set()
    for frames in prepared.values():
        years_present.update(
            int(year)
            for year in _test_years(frames, target_col, model_col, year_col)
        )
    years = np.array(sorted(years_present), dtype=int)
    observed = {
        name: _observed_temporal_r(
            frames,
            target_col,
            model_col,
            loc_col=loc_col,
            min_years=min_years,
        )
        for name, frames in prepared.items()
    }
    if len(years) < 2:
        return {
            name: TemporalBootstrapResult(
                observed=observed[name],
                replicates=np.full(n_boot, np.nan),
                n_boot=n_boot,
                seed=seed,
                n_seeds=len(frames),
                years=years,
            )
            for name, frames in prepared.items()
        }

    generator = rng if rng is not None else np.random.default_rng(seed)
    uniform = np.full(len(years), 1.0 / len(years))
    for name, frames in prepared.items():
        uniform_score = temporal_r_given_year_weights(
            frames,
            uniform,
            target_col,
            model_col,
            loc_col=loc_col,
            year_col=year_col,
            min_years=min_years,
            years=years,
        )
        if not np.isclose(
            uniform_score, observed[name], rtol=0.0, atol=1e-8, equal_nan=True
        ):
            raise RuntimeError(
                f"Equal year weights do not reproduce the temporal score for {name}: "
                f"weighted={uniform_score}, existing={observed[name]}"
            )

    weights = generator.dirichlet(np.ones(len(years)), size=n_boot)
    results: dict[str, TemporalBootstrapResult] = {}
    for name, frames in prepared.items():
        panels = [
            _region_panel(
                frame,
                years,
                target_col,
                model_col,
                loc_col=loc_col,
                year_col=year_col,
                min_years=min_years,
            )
            for frame in frames
        ]
        results[name] = TemporalBootstrapResult(
            observed=observed[name],
            replicates=_seed_averaged_replicates(panels, weights),
            n_boot=n_boot,
            seed=seed,
            n_seeds=len(frames),
            years=years,
        )
    return results


@dataclass(frozen=True)
class PairedTemporalDifference:
    """Crop-level difference of two median temporal scores under shared weights."""

    model_a: str
    model_b: str
    observed: float
    replicates: np.ndarray
    n_countries: int

    def quantile(self, q: float) -> float:
        finite = self.replicates[np.isfinite(self.replicates)]
        if finite.size == 0:
            return float("nan")
        return float(np.quantile(finite, q))

    @property
    def ci_low(self) -> float:
        return self.quantile(0.025)

    @property
    def ci_high(self) -> float:
        return self.quantile(0.975)

    @property
    def frac_positive(self) -> float:
        finite = self.replicates[np.isfinite(self.replicates)]
        if finite.size == 0:
            return float("nan")
        return float(np.mean(finite > 0))

    @property
    def excludes_zero(self) -> bool:
        return bool(self.ci_low > 0 or self.ci_high < 0)


def crop_level_paired_differences(
    country_replicates: Mapping[str, Mapping[str, np.ndarray]],
    country_observed: Mapping[str, Mapping[str, float]],
    pairs: list[tuple[str, str]] | None = None,
) -> list[PairedTemporalDifference]:
    """Median-across-countries difference for each model pair.

    A country enters a pair only when both models have a score there. Each
    replicate subtracts the two crop medians computed from the same draw index,
    which is a paired comparison only when that index is the same year
    reweighting in every country.
    """
    if not country_replicates:
        return []
    model_names: list[str] = []
    for scores in country_replicates.values():
        for name in scores:
            if name not in model_names:
                model_names.append(name)
    selected = pairs if pairs is not None else list(combinations(model_names, 2))
    differences: list[PairedTemporalDifference] = []
    for model_a, model_b in selected:
        countries = [
            country
            for country, scores in country_replicates.items()
            if model_a in scores
            and model_b in scores
            and np.isfinite(country_observed[country][model_a])
            and np.isfinite(country_observed[country][model_b])
        ]
        if not countries:
            differences.append(
                PairedTemporalDifference(
                    model_a=model_a,
                    model_b=model_b,
                    observed=float("nan"),
                    replicates=np.array([], dtype=float),
                    n_countries=0,
                )
            )
            continue
        observed = float(
            np.nanmedian([country_observed[c][model_a] for c in countries])
            - np.nanmedian([country_observed[c][model_b] for c in countries])
        )
        stack_a = np.vstack([country_replicates[c][model_a] for c in countries])
        stack_b = np.vstack([country_replicates[c][model_b] for c in countries])
        replicates = np.nanmedian(stack_a, axis=0) - np.nanmedian(stack_b, axis=0)
        differences.append(
            PairedTemporalDifference(
                model_a=model_a,
                model_b=model_b,
                observed=observed,
                replicates=replicates,
                n_countries=len(countries),
            )
        )
    return differences
