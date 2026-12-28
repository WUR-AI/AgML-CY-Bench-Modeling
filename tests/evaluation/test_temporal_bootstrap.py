"""Year-cluster Bayesian bootstrap of the median temporal correlation."""

import numpy as np
import pandas as pd

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.evaluation.temporal_bootstrap import (
    _weighted_region_correlations,
    bayesian_bootstrap_paired_models,
    bayesian_bootstrap_temporal_r,
    crop_level_paired_differences,
    temporal_r_given_year_weights,
)
from cybench.evaluation.temporal_null import median_temporal_r


def _panel(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for region in range(4):
        years = np.arange(2018, 2023)
        observed = rng.normal(size=5)
        predicted = 0.7 * observed + rng.normal(scale=0.4, size=5)
        if region == 0:
            years = years[:2]
            observed = observed[:2]
            predicted = predicted[:2]
        if region == 1:
            years = years[:4]
            observed = observed[:4]
            predicted = predicted[:4]
        for year, y, yhat in zip(years, observed, predicted):
            rows.append(
                {
                    KEY_LOC: f"R{region}",
                    KEY_YEAR: int(year),
                    KEY_TARGET: float(y),
                    "preds": float(yhat),
                }
            )
    rows.append({KEY_LOC: "R2", KEY_YEAR: 2022, KEY_TARGET: np.nan, "preds": 1.0})
    return pd.DataFrame(rows)


def _weighted_r(y, yhat, weights) -> float:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    mean_y = np.sum(w * y)
    mean_yhat = np.sum(w * yhat)
    dy = y - mean_y
    dhat = yhat - mean_yhat
    numer = np.sum(w * dy * dhat)
    denom = np.sqrt(np.sum(w * dy**2) * np.sum(w * dhat**2))
    return float(numer / denom)


def test_equal_weights_match_published_temporal_score():
    df = _panel()
    years = np.arange(2018, 2023)
    score = temporal_r_given_year_weights(df, np.full(5, 0.2), years=years)
    assert np.isclose(score, median_temporal_r(df), atol=1e-8)


def test_missing_year_uses_renormalized_weights():
    y = np.array([5.0, 6.0, 4.0, 7.0, 1.0])
    yhat = np.array([5.2, 5.5, 4.4, 6.8, 8.0])
    weights = np.array([0.05, 0.31, 0.22, 0.40, 0.02])
    mask = np.array([[True, True, True, True, False]])
    got = _weighted_region_correlations(y[None, :], yhat[None, :], mask, weights)[0, 0]
    expected = _weighted_r(y[:4], yhat[:4], weights[:4])
    assert np.isclose(got, expected)

    present = _weighted_region_correlations(
        y[None, :], yhat[None, :], np.ones((1, 5), dtype=bool), weights
    )[0, 0]
    assert np.isclose(present, _weighted_r(y, yhat, weights))
    assert not np.isclose(got, present)


def test_country_score_is_median_of_renormalized_region_correlations():
    weights = np.array([0.05, 0.31, 0.22, 0.40, 0.02])
    full_y = np.array([5.0, 6.0, 4.0, 7.0, 1.0])
    full_yhat = np.array([5.2, 5.5, 4.4, 6.8, 8.0])
    short_y = np.array([5.0, 6.0, 4.0, 7.0])
    short_yhat = np.array([5.2, 5.5, 4.4, 6.8])
    rows = []
    for year, y, yhat in zip(range(2018, 2023), full_y, full_yhat):
        rows.append({KEY_LOC: "full", KEY_YEAR: year, KEY_TARGET: y, "preds": yhat})
    for year, y, yhat in zip(range(2018, 2022), short_y, short_yhat):
        rows.append({KEY_LOC: "short", KEY_YEAR: year, KEY_TARGET: y, "preds": yhat})
    score = temporal_r_given_year_weights(
        pd.DataFrame(rows), weights, years=np.arange(2018, 2023)
    )
    expected = np.median(
        [
            _weighted_r(full_y, full_yhat, weights),
            _weighted_r(short_y, short_yhat, weights[:4]),
        ]
    )
    assert np.isclose(score, expected)


def test_seed_average_uses_the_same_year_weights():
    frame_a = _panel(seed=1)
    frame_b = _panel(seed=2)
    weights = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    years = np.arange(2018, 2023)
    combined = temporal_r_given_year_weights(
        [frame_a, frame_b], weights, years=years
    )
    separate = np.mean(
        [
            temporal_r_given_year_weights(frame_a, weights, years=years),
            temporal_r_given_year_weights(frame_b, weights, years=years),
        ]
    )
    assert np.isclose(combined, separate)


def test_bootstrap_interval_and_reproducibility():
    df = _panel()
    first = bayesian_bootstrap_temporal_r(df, n_boot=400, seed=0)
    second = bayesian_bootstrap_temporal_r(df, n_boot=400, seed=0)
    assert first.observed == median_temporal_r(df)
    assert first.replicates.shape == (400,)
    assert np.isfinite(first.replicates).all()
    assert first.ci_low <= first.quantile(0.5) <= first.ci_high
    assert np.array_equal(first.years, np.arange(2018, 2023))
    assert np.allclose(first.replicates, second.replicates)


def test_paired_bootstrap_uses_one_weight_draw_for_every_model():
    frame_a = _panel(seed=1)
    frame_b = _panel(seed=2)
    paired = bayesian_bootstrap_paired_models(
        {"a": frame_a, "b": frame_b}, n_boot=300, seed=0
    )
    alone = bayesian_bootstrap_temporal_r(frame_a, n_boot=300, seed=0)
    assert np.allclose(paired["a"].replicates, alone.replicates)
    assert not np.allclose(paired["a"].replicates, paired["b"].replicates)


def test_identical_models_have_zero_paired_difference():
    frame = _panel()
    paired = bayesian_bootstrap_paired_models(
        {"a": frame, "b": frame.copy()}, n_boot=100, seed=1
    )
    assert np.allclose(paired["a"].replicates, paired["b"].replicates)
    difference = crop_level_paired_differences(
        {"US": {name: result.replicates for name, result in paired.items()}},
        {"US": {name: result.observed for name, result in paired.items()}},
    )
    assert len(difference) == 1
    assert difference[0].n_countries == 1
    assert np.allclose(difference[0].replicates, 0.0)
    assert difference[0].observed == 0.0


def test_crop_difference_uses_the_same_draw_in_every_country():
    replicates = {
        "US": {"a": np.array([0.1, 0.4]), "b": np.array([0.0, 0.1])},
        "FR": {"a": np.array([0.3, 0.2]), "b": np.array([0.3, 0.5])},
        "BR": {"a": np.array([0.9, 0.9])},
    }
    observed = {
        "US": {"a": 0.2, "b": 0.05},
        "FR": {"a": 0.4, "b": 0.1},
        "BR": {"a": 0.9},
    }
    difference = crop_level_paired_differences(replicates, observed, pairs=[("a", "b")])
    assert difference[0].n_countries == 2
    assert np.isclose(difference[0].observed, np.median([0.2, 0.4]) - np.median([0.05, 0.1]))
    assert np.allclose(difference[0].replicates, [0.05, 0.0])


def test_model_missing_a_year_still_matches_the_unweighted_score():
    full = _panel()
    short = full[full[KEY_YEAR] < 2022].copy()
    short["preds"] = short[KEY_TARGET]
    paired = bayesian_bootstrap_paired_models(
        {"full": full, "short": short}, n_boot=20, seed=0
    )
    assert np.isclose(paired["short"].observed, median_temporal_r(short))
    assert paired["full"].years.shape == paired["short"].years.shape


def test_constant_series_matches_published_metric():
    rows = []
    for year, yhat in zip(range(2018, 2023), [1.0, 2.0, 3.0, 4.0, 5.0]):
        rows.append(
            {KEY_LOC: "flat", KEY_YEAR: year, KEY_TARGET: 3.0, "preds": yhat}
        )
    for year in range(2018, 2023):
        rows.append(
            {KEY_LOC: "signal", KEY_YEAR: year, KEY_TARGET: float(year), "preds": float(year)}
        )
    df = pd.DataFrame(rows)
    weights = np.full(5, 0.2)
    assert np.isclose(
        temporal_r_given_year_weights(df, weights),
        median_temporal_r(df),
        atol=1e-8,
        equal_nan=True,
    )
