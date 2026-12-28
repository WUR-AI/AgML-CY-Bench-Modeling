"""Training-only LPJmL recalibration does not use test-year yields."""

import numpy as np
import pandas as pd
import pytest

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.runs.analysis.lpjml_calibration import (
    apply_calibration,
    calibrate_test_years,
    calibrate_walk_forward,
    fit_affine,
    fit_bias_only,
)


def test_bias_only_shifts_by_the_training_mean_gap():
    alpha, beta = fit_bias_only(np.array([10.0, 12.0, 14.0]), np.array([1.0, 2.0, 3.0]))
    assert beta == 1.0
    assert alpha == pytest.approx(10.0)
    assert apply_calibration(np.array([3.0]), alpha, beta)[0] == pytest.approx(13.0)


def test_affine_recovers_a_known_training_line():
    p = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = 1.5 + 2.0 * p
    alpha, beta = fit_affine(y, p, min_std=0.1)
    assert alpha == pytest.approx(1.5)
    assert beta == pytest.approx(2.0)


def test_affine_refuses_a_flat_lpjml_series():
    assert fit_affine(np.array([1.0, 2.0, 3.0]), np.array([4.0, 4.0, 4.0]), min_std=0.1) is None


def test_coefficients_are_frozen_from_training_years_only():
    train = pd.DataFrame(
        {
            KEY_LOC: ["A", "A", "A", "A", "A", "B"],
            KEY_TARGET: [2.0, 4.0, 6.0, 8.0, 10.0, 100.0],
            "lpj": [1.0, 2.0, 3.0, 4.0, 5.0, 50.0],
        }
    )
    test = pd.DataFrame(
        {
            KEY_LOC: ["A", "B"],
            KEY_YEAR: [2019, 2019],
            KEY_TARGET: [0.0, 0.0],
            "lpj": [6.0, 60.0],
        }
    )
    leaked = test.copy()
    leaked[KEY_TARGET] = [999.0, 999.0]

    held = calibrate_test_years(train, test, kind="affine", min_location_years=5, min_std=0.1)
    contaminated = calibrate_test_years(
        train, leaked, kind="affine", min_location_years=5, min_std=0.1
    )
    assert held["alpha"].to_numpy() == pytest.approx(contaminated["alpha"].to_numpy())
    assert held["beta"].to_numpy() == pytest.approx(contaminated["beta"].to_numpy())

    region_a = held.loc[held[KEY_LOC] == "A"].iloc[0]
    assert region_a["scope"] == "region"
    assert region_a["beta"] == pytest.approx(2.0)
    assert region_a["prediction"] == pytest.approx(12.0)

    # One training year is below the region minimum, so B uses the country line.
    region_b = held.loc[held[KEY_LOC] == "B"].iloc[0]
    assert region_b["scope"] == "country"
    country_alpha, country_beta = fit_affine(
        train[KEY_TARGET].to_numpy(), train["lpj"].to_numpy(), min_std=0.1
    )
    assert region_b["prediction"] == pytest.approx(country_alpha + country_beta * 60.0)


def test_walk_forward_refits_each_origin_without_that_years_yield():
    history = pd.DataFrame(
        {
            KEY_LOC: ["A"] * 6,
            KEY_YEAR: [2014, 2015, 2016, 2017, 2018, 2019],
            KEY_TARGET: [2.0, 4.0, 6.0, 8.0, 0.0, 999.0],
            "lpj": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    test = history.loc[history[KEY_YEAR].isin([2018, 2019])].copy()
    leaked = history.copy()
    leaked.loc[leaked[KEY_YEAR] == 2019, KEY_TARGET] = -999.0

    held = calibrate_walk_forward(
        history, test, kind="affine", min_location_years=4, min_std=0.1
    )
    contaminated = calibrate_walk_forward(
        leaked, test, kind="affine", min_location_years=4, min_std=0.1
    )
    assert held["prediction"].to_numpy() == pytest.approx(contaminated["prediction"].to_numpy())

    year_2018 = held.loc[held[KEY_YEAR] == 2018].iloc[0]
    # 2014–2017 lie on y = 2P, so the 2018 origin predicts 10. The 2018 yield is unused.
    assert year_2018["beta"] == pytest.approx(2.0)
    assert year_2018["prediction"] == pytest.approx(10.0)

    year_2019 = held.loc[held[KEY_YEAR] == 2019].iloc[0]
    # 2019's training window includes the 2018 observation, so the slope changes.
    assert year_2019["beta"] != pytest.approx(2.0)
    assert year_2019["prediction"] != pytest.approx(12.0)
