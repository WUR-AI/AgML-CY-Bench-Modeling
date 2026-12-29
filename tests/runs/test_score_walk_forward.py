from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.runs.score_walk_forward import (
    load_pooled_predictions,
    score_walk_forward_run,
    write_score_outputs,
)


def _write_year_preds(run_dir: Path, year: int, seed: int, rows: list[tuple[str, float, float]]) -> None:
    split = run_dir / str(year) / str(seed)
    split.mkdir(parents=True)
    pd.DataFrame(
        {
            KEY_LOC: [loc for loc, _, _ in rows],
            KEY_YEAR: [year] * len(rows),
            "targets": [y for _, y, _ in rows],
            "preds": [yhat for _, _, yhat in rows],
        }
    ).to_csv(split / "test_preds.csv", index=False)


def _make_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "maize_NL_ridge_walk_forward_eos"
    hydra_dir = run_dir / ".hydra"
    hydra_dir.mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create({"model": {"_target_": "cybench.models.sklearn_models.Ridge"}}),
        hydra_dir / "config.yaml",
    )
    for year, offset in ((2018, 0.0), (2019, 1.0), (2020, 2.0)):
        _write_year_preds(
            run_dir,
            year,
            42,
            [
                ("NL11", 10.0 + offset, 10.2 + offset),
                ("NL12", 11.0 + offset, 10.8 + offset),
                ("NL13", 12.0 + offset, 12.1 + offset),
            ],
        )
    return run_dir


def test_load_pooled_predictions_concatenates_years(tmp_path):
    run_dir = _make_run(tmp_path)
    pooled = load_pooled_predictions(run_dir, seed=42, model_col="Ridge")
    assert len(pooled) == 9
    assert sorted(pooled[KEY_YEAR].unique()) == [2018, 2019, 2020]
    assert KEY_TARGET in pooled.columns
    assert "Ridge" in pooled.columns


def test_score_walk_forward_run_computes_temporal_metrics(tmp_path):
    run_dir = _make_run(tmp_path)
    result = score_walk_forward_run(run_dir)
    metrics = result["metrics"]
    assert result["seeds"] == [42]
    assert metrics["n_years"] == 3
    assert metrics["n_regions"] == 3
    assert metrics["temporal"]["n_slices_regions"] == 3
    assert pd.notna(metrics["temporal"]["r2_typical_region"])
    assert pd.notna(metrics["anomaly"]["r2_typical_region"])


def test_write_score_outputs(tmp_path):
    run_dir = _make_run(tmp_path)
    result = score_walk_forward_run(run_dir)
    write_score_outputs(result, run_dir)
    assert (run_dir / "walk_forward_metrics.yaml").exists()
    preds = pd.read_csv(run_dir / "walk_forward_preds.csv")
    assert len(preds) == 9
    assert set(preds["seed"]) == {42}


def test_score_walk_forward_run_missing_preds(tmp_path):
    with pytest.raises(ValueError, match="No walk-forward predictions"):
        score_walk_forward_run(tmp_path)


def test_score_walk_forward_run_checks_legacy_year_directories(tmp_path):
    run_dir = _make_run(tmp_path)
    (run_dir / "2020" / "42" / "test_preds.csv").unlink()
    with pytest.raises(ValueError, match="2020/42"):
        score_walk_forward_run(run_dir)


def test_score_walk_forward_run_checks_planned_years_and_seeds(tmp_path):
    run_dir = _make_run(tmp_path)
    OmegaConf.save(
        OmegaConf.create({"years": [2018, 2019, 2020, 2021], "seeds": [42, 43]}),
        run_dir / "walk_forward_plan.yaml",
    )
    with pytest.raises(ValueError, match="2018/43.*2021/42"):
        score_walk_forward_run(run_dir)
    with pytest.warns(UserWarning, match="2021/42"):
        result = score_walk_forward_run(run_dir, seed=42, allow_partial=True)
    assert result["metrics"]["n_years"] == 3
