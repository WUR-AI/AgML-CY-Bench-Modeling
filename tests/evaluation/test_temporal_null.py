"""The permutation null must reproduce the existing temporal correlation."""

import numpy as np
import pandas as pd

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.evaluation.aggregated_metrics import compute_report_metrics
from cybench.evaluation.temporal_null import (
    median_temporal_r,
    permutation_null_temporal_r,
)


def _panel(n_regions: int = 6, n_years: int = 5, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for region in range(n_regions):
        years = np.arange(2018, 2018 + n_years)
        observed = rng.normal(size=n_years)
        predicted = 0.8 * observed + rng.normal(scale=0.3, size=n_years)
        if region == 0:
            years = years[:2]
            observed = observed[:2]
            predicted = predicted[:2]
        for year, y, yhat in zip(years, observed, predicted):
            rows.append(
                {
                    KEY_LOC: f"R{region}",
                    KEY_YEAR: int(year),
                    KEY_TARGET: float(y),
                    "preds": float(yhat),
                }
            )
    rows.append({KEY_LOC: "R1", KEY_YEAR: 2030, KEY_TARGET: np.nan, "preds": 1.0})
    return pd.DataFrame(rows)


def test_median_temporal_r_matches_report_metrics():
    df = _panel()
    report = compute_report_metrics(df, KEY_TARGET, "preds")
    assert median_temporal_r(df) == report["temporal"]["r_typical_region"]


def test_unpermuted_null_matches_existing_metric():
    df = _panel()
    result = permutation_null_temporal_r(df, n_perm=20, seed=0)
    assert result.observed == median_temporal_r(df)
    assert result.null.shape == (20,)
    assert np.isfinite(result.null).all()


def test_seed_average_matches_mean_of_frames():
    frame_a = _panel(seed=1)
    frame_b = _panel(seed=2)
    result = permutation_null_temporal_r([frame_a, frame_b], n_perm=10, seed=0)
    expected = np.mean([median_temporal_r(frame_a), median_temporal_r(frame_b)])
    assert result.observed == expected
    assert result.n_seeds == 2


def test_null_values_are_within_region_permutations():
    from itertools import permutations

    from cybench.evaluation.temporal_null import (
        _null_one_frame,
        _pearson_against_permutations,
    )

    y = np.array([1.0, 3.0, 2.0, 8.0, 5.0])
    yhat = np.array([0.2, 1.1, 4.0, 3.0, 7.5])
    _, null = _null_one_frame([(y, yhat)], n_perm=400, rng=np.random.default_rng(1))
    perms = np.asarray(list(permutations(range(len(y)))))
    allowed = _pearson_against_permutations(y, yhat[perms])
    assert null.shape == (400,)
    for value in null:
        assert np.any(np.isclose(value, allowed, atol=1e-8))


def test_p_value_definition():
    df = _panel()
    result = permutation_null_temporal_r(df, n_perm=30, seed=0)
    n_ge = int(np.sum(result.null >= result.observed))
    assert result.p_value == (1 + n_ge) / (30 + 1)
