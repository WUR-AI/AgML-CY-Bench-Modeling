"""Tests for scoring stored models on yield-outlier rows."""

from pathlib import Path

import pandas as pd
import pytest

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.datasets.dataset import PandasDataset
from cybench.runs.analysis.include_yield_outliers import (
    align_predictions,
    assert_output_outside_baselines,
    combined_prediction_frame,
    latest_country_baselines,
    max_abs_pred_diff,
    merge_metric_rows,
    select_model_specs,
    select_score_rows,
    subset_unscored_rows,
)


def test_align_predictions_keeps_saved_rows_and_marks_added():
    saved = pd.DataFrame(
        {
            KEY_LOC: ["NL11", "NL12"],
            KEY_YEAR: [2016, 2016],
            "targets": [12.3, 10.0],
            "preds": [14.149, 12.540],
        }
    )
    new = pd.DataFrame(
        {
            KEY_LOC: ["NL11", "NL12", "NL13"],
            KEY_YEAR: [2016, 2016, 2016],
            KEY_TARGET: [12.3, 10.0, 18.0],
            "preds": [14.1492, 12.5404, 17.0],
        }
    )
    overlap, added, missing = align_predictions(saved, new)
    assert missing.empty
    assert len(overlap) == 2
    assert list(added[KEY_LOC]) == ["NL13"]
    assert max_abs_pred_diff(overlap) < 1e-3


def test_align_predictions_reports_saved_rows_missing_from_new():
    saved = pd.DataFrame(
        {
            KEY_LOC: ["NL11"],
            KEY_YEAR: [2016],
            "targets": [12.3],
            "preds": [14.0],
        }
    )
    new = pd.DataFrame(
        {
            KEY_LOC: ["NL99"],
            KEY_YEAR: [2016],
            KEY_TARGET: [9.0],
            "preds": [8.0],
        }
    )
    overlap, added, missing = align_predictions(saved, new)
    assert overlap.empty
    assert len(added) == 1
    assert list(missing[KEY_LOC]) == ["NL11"]


def test_select_score_rows_keeps_outliers_and_one_official_row():
    index = pd.MultiIndex.from_tuples(
        [("NL11", 2016), ("NL13", 2016)],
        names=[KEY_LOC, KEY_YEAR],
    )
    dataset = PandasDataset(
        cfg=None,
        y=pd.DataFrame({KEY_TARGET: [12.3, 18.0]}, index=index),
        x=pd.DataFrame({"feature": [1.0, 2.0]}, index=index),
    )
    saved = pd.DataFrame(
        {
            KEY_LOC: ["NL11"],
            KEY_YEAR: [2016],
            "targets": [12.3],
            "preds": [14.1],
        }
    )
    score, checks = select_score_rows(dataset, saved, n_check=1, seed=42)
    assert score is not None
    assert checks == [("NL11", 2016)]
    assert list(score.y.index.get_level_values(KEY_LOC)) == ["NL13", "NL11"]
    outliers_only, no_checks = select_score_rows(dataset, saved, n_check=0)
    assert no_checks == []
    assert outliers_only is not None
    assert list(outliers_only.y.index.get_level_values(KEY_LOC)) == ["NL13"]


def test_subset_unscored_rows_keeps_only_rows_absent_from_saved():
    index = pd.MultiIndex.from_tuples(
        [("NL11", 2016), ("NL13", 2016)],
        names=[KEY_LOC, KEY_YEAR],
    )
    dataset = PandasDataset(
        cfg=None,
        y=pd.DataFrame({KEY_TARGET: [12.3, 18.0]}, index=index),
        x=pd.DataFrame({"feature": [1.0, 2.0]}, index=index),
    )
    saved = pd.DataFrame(
        {
            KEY_LOC: ["NL11"],
            KEY_YEAR: [2016],
            "targets": [12.3],
            "preds": [14.1],
        }
    )
    subset = subset_unscored_rows(dataset, saved)
    assert subset is not None
    assert list(subset.y.index.get_level_values(KEY_LOC)) == ["NL13"]
    both_saved = pd.DataFrame(
        {
            KEY_LOC: ["NL11", "NL13"],
            KEY_YEAR: [2016, 2016],
            "targets": [12.3, 18.0],
            "preds": [14.1, 17.0],
        }
    )
    assert subset_unscored_rows(dataset, both_saved) is None


def test_combined_frame_keeps_saved_predictions_and_appends_outliers():
    saved = pd.DataFrame(
        {
            KEY_LOC: ["NL11"],
            KEY_YEAR: [2016],
            "targets": [12.300],
            "preds": [14.149],
        }
    )
    added = pd.DataFrame(
        {
            KEY_LOC: ["NL13"],
            KEY_YEAR: [2016],
            KEY_TARGET: [18.0],
            "preds": [17.2],
        }
    )
    combined = combined_prediction_frame(saved, added)
    assert list(combined[KEY_LOC]) == ["NL11", "NL13"]
    assert combined.loc[0, "preds"] == 14.149
    assert bool(combined.loc[0, "added_outlier"]) is False
    assert bool(combined.loc[1, "added_outlier"]) is True
    unchanged = combined_prediction_frame(saved, added.iloc[0:0])
    assert len(unchanged) == 1
    assert list(unchanged["preds"]) == [14.149]


def test_latest_country_baselines_keeps_highest_eos_version(tmp_path: Path):
    (tmp_path / "baselines_DE_eos_v1").mkdir()
    (tmp_path / "baselines_DE_eos_v4").mkdir()
    (tmp_path / "baselines_DE_mid_v9").mkdir()
    (tmp_path / "baselines_NL_eos_v5").mkdir()
    found = [(country, version) for country, version, _path in latest_country_baselines(tmp_path)]
    assert found == [("DE", 4), ("NL", 5)]


def test_latest_baseline_skips_empty_newer_version(tmp_path: Path):
    finished = tmp_path / "baselines_NL_eos_v4"
    finished.mkdir()
    (finished / "maize_NL_ridge_walk_forward_eos_1").mkdir()
    newer = tmp_path / "baselines_NL_eos_v5"
    newer.mkdir()
    found = [
        (country, version)
        for country, version, _path in latest_country_baselines(tmp_path, min_walk_forward=1)
    ]
    assert found == [("NL", 4)]


def test_merge_metric_rows_keeps_other_models():
    previous = pd.DataFrame(
        {"crop": ["maize", "maize"], "model": ["ridge", "xgboost"], "r_included": [0.1, 0.2]}
    )
    fresh = pd.DataFrame({"crop": ["maize"], "model": ["xgboost"], "r_included": [0.9]})
    merged = merge_metric_rows(previous, fresh)
    assert list(merged["model"]) == ["ridge", "xgboost"]
    assert list(merged["r_included"]) == [0.1, 0.9]


def test_representative_gpu_slugs_resolve():
    specs = {spec.slug: spec for spec in select_model_specs("tabdpt,tst_lf")}
    assert specs["tabdpt"].framework == "pandas"
    assert specs["tabdpt"].needs_gpu is True
    assert specs["tst_lf"].framework == "torch"
    assert specs["tst_lf"].feature_design is False


def test_cpu_pandas_preset_keeps_tabular_models():
    slugs = [spec.slug for spec in select_model_specs("cpu-pandas")]
    assert "ridge" in slugs
    assert "lightgbm" in slugs
    assert "average" in slugs
    assert "lstm_lf" not in slugs
    assert "tabpfn" not in slugs


def test_output_dir_inside_baselines_is_rejected(tmp_path: Path):
    baselines = tmp_path / "baselines"
    baselines.mkdir()
    with pytest.raises(ValueError, match="Refusing to write"):
        assert_output_outside_baselines(baselines / "include_yield_outliers", baselines)
