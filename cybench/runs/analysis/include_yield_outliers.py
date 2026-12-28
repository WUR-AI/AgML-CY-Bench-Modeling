#!/usr/bin/env python3
"""Predict yield-outlier rows with stored models and recompute metrics.

Training drops ``flag_yield_outlier`` samples. This script keeps that model,
keeps the non-positive yield drop, and scores the previously removed rows.

The dataset normalizer is copied from a filtered build (the same fit the
stored model saw). It is not re-estimated on the extra rows. Tabular models
are given the feature columns stored on the checkpoint when those names are
present; otherwise mRMR is replayed on the filtered training years only.

Results are written under ``--output-dir``. The script refuses to write inside
``--baselines-dir``.

Example::

    poetry run python cybench/runs/analysis/include_yield_outliers.py \\
        --baselines-dir /path/to/baselines_NL_eos_v4 \\
        --crop maize --country NL --model ridge --horizon eos \\
        --seeds 42 --output-dir /path/to/include_yield_outliers

    poetry run python cybench/runs/analysis/include_yield_outliers.py \\
        --baselines-dir /path/to/baselines_DE_eos_v4 \\
        --country DE --crops maize,wheat --models cpu-pandas --seeds auto \\
        --output-dir /path/to/include_yield_outliers/DE
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.datasets.data_factory import DataFactory
from cybench.datasets.dataset import BaseDataset, PandasDataset
from cybench.evaluation.aggregated_metrics import compute_report_metrics
from cybench.runs.analysis.benchmark_run_catalog import (
    discover_benchmark_runs,
    flatten_report_metrics,
)
from cybench.runs.analysis.shap_importance_lib import (
    CONF_DIR,
    ShapRunSpec,
    _prepare_model_cfg,
    compose_dataset_overrides,
    find_saved_model_artifact,
    find_screening_split_dir,
    find_walk_forward_run_dir,
    iter_walk_forward_origins,
    load_saved_walk_forward_model,
    model_run_name,
)
from cybench.util.config_utils import reload_config_with_overrides
from cybench.runs.analysis.collect_walk_forward_results import discover_run_seeds
from cybench.runs.slurm.benchmark_submit_lib import (
    VERY_LARGE_REGION_THRESHOLD,
    count_regions,
)
from cybench.util.feature_selection import fit_mrmr_on_years
from cybench.util.validation import (
    default_screening_validation_cfg,
    get_screening_pre_test_years,
)

log = logging.getLogger(__name__)

KEY_COLUMNS = (KEY_LOC, KEY_YEAR)
# Walk-forward repetitions use experiment.seed as the first seed. Year splits
# and the normalizer fit follow that seed, not the repetition index.
SCREENING_SEED = 42
# Official rows mixed into each score batch so a few stored predictions can be compared.
N_CHECK_ROWS = 8
CPU_PANDAS_PRESET = "cpu-pandas"
MODELS_FILE = Path(__file__).resolve().parents[1] / "slurm" / "models.txt"
_BASELINE_DIR_RE = re.compile(
    r"^baselines_(?P<country>[A-Za-z]{2})_(?P<batch_hz>eos|mid|qtr|early)_v(?P<version>\d+)$"
)


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    framework: str
    feature_design: bool
    needs_gpu: bool


def load_model_specs(path: Path | None = None) -> list[ModelSpec]:
    """Read ``models.txt`` (slug, framework, hp_search, feature_design, needs_gpu)."""
    source = path or MODELS_FILE
    specs: list[ModelSpec] = []
    for raw in source.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"Expected 5 columns in {source}: {raw!r}")
        slug, framework, _hp, feature_design, needs_gpu = parts[:5]
        specs.append(
            ModelSpec(
                slug=slug,
                framework=framework,
                feature_design=feature_design == "yes",
                needs_gpu=needs_gpu == "yes",
            )
        )
    return specs


def select_model_specs(token: str, specs: list[ModelSpec] | None = None) -> list[ModelSpec]:
    """Resolve ``cpu-pandas`` or a comma-separated slug list."""
    table = specs if specs is not None else load_model_specs()
    if token == CPU_PANDAS_PRESET:
        return [spec for spec in table if spec.framework == "pandas" and not spec.needs_gpu]
    wanted = [part.strip() for part in token.split(",") if part.strip()]
    by_slug = {spec.slug: spec for spec in table}
    missing = [slug for slug in wanted if slug not in by_slug]
    if missing:
        known = ", ".join(spec.slug for spec in table)
        raise ValueError(f"Unknown model slug(s): {', '.join(missing)}. Known: {known}")
    return [by_slug[slug] for slug in wanted]


def _walk_forward_run_count(path: Path) -> int:
    return sum(1 for child in path.iterdir() if child.is_dir() and "walk_forward" in child.name)


def latest_country_baselines(
    root: Path,
    *,
    horizon_tag: str = "eos",
    min_walk_forward: int = 0,
) -> list[tuple[str, int, Path]]:
    """Highest ``baselines_{CC}_{horizon}_vN`` directory for each country.

    ``min_walk_forward`` skips incomplete later versions (an empty ``v5`` must
    not replace a finished ``v4``).
    """
    if not root.is_dir():
        raise FileNotFoundError(f"Baselines root not found: {root}")
    best: dict[str, tuple[int, Path]] = {}
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _BASELINE_DIR_RE.match(entry.name)
        if match is None or match.group("batch_hz") != horizon_tag:
            continue
        if min_walk_forward and _walk_forward_run_count(entry) < min_walk_forward:
            continue
        country = match.group("country").upper()
        version = int(match.group("version"))
        current = best.get(country)
        if current is None or version > current[0]:
            best[country] = (version, entry)
    return [(country, version, path) for country, (version, path) in sorted(best.items())]


def write_country_manifest(
    root: Path,
    dest: Path,
    *,
    horizon_tag: str = "eos",
) -> Path:
    """Write ``country version baselines_dir memory`` rows for the latest batches."""
    lines: list[str] = []
    for country, version, path in latest_country_baselines(
        root, horizon_tag=horizon_tag, min_walk_forward=8
    ):
        memory = (
            "96G"
            if count_regions(country) >= VERY_LARGE_REGION_THRESHOLD
            else "64G"
        )
        lines.append(f"{country}\t{version}\t{path}\t{memory}\n")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(lines), encoding="utf-8")
    return dest


def assert_output_outside_baselines(output_dir: Path, baselines_dir: Path) -> None:
    """Refuse to write into the official baselines tree."""
    output_resolved = output_dir.resolve()
    baselines_resolved = baselines_dir.resolve()
    if output_resolved == baselines_resolved or baselines_resolved in output_resolved.parents:
        raise ValueError(
            f"Refusing to write {output_resolved} inside baselines directory {baselines_resolved}"
        )


def prediction_frame(dataset: BaseDataset, preds: np.ndarray) -> pd.DataFrame:
    """One row per dataset sample, in dataset order."""
    indices = dataset.indices.reset_index(drop=True)  # type: ignore[attr-defined]
    values = np.asarray(preds, dtype=float).reshape(-1)
    targets = np.asarray(dataset.targets, dtype=float).reshape(-1)
    if len(values) != len(indices) or len(targets) != len(indices):
        raise ValueError(
            f"Prediction length {len(values)} does not match {len(indices)} dataset rows"
        )
    frame = pd.DataFrame(
        {
            KEY_LOC: indices[KEY_LOC].astype(str).to_numpy(),
            KEY_YEAR: indices[KEY_YEAR].astype(int).to_numpy(),
            KEY_TARGET: targets,
            "preds": values,
        }
    )
    return frame


def _key_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[KEY_LOC] = out[KEY_LOC].astype(str)
    out[KEY_YEAR] = out[KEY_YEAR].astype(int)
    return out


def align_predictions(
    saved: pd.DataFrame,
    new: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split new predictions into overlap with the saved file, added rows, and missing saved rows.

    Returns
    -------
    overlap
        Saved rows that also appear in ``new``, with ``preds_saved`` and ``preds_new``.
    added
        Rows present only in ``new`` (the previously filtered samples).
    missing
        Saved rows absent from ``new``.
    """
    saved_k = _key_frame(saved)
    new_k = _key_frame(new)
    overlap = saved_k.merge(new_k, on=list(KEY_COLUMNS), how="inner", suffixes=("_saved", "_new"))
    added = new_k.merge(saved_k[list(KEY_COLUMNS)], on=list(KEY_COLUMNS), how="left", indicator=True)
    added = added.loc[added["_merge"] == "left_only"].drop(columns=["_merge"])
    missing = saved_k.merge(new_k[list(KEY_COLUMNS)], on=list(KEY_COLUMNS), how="left", indicator=True)
    missing = missing.loc[missing["_merge"] == "left_only"].drop(columns=["_merge"])
    return overlap.reset_index(drop=True), added.reset_index(drop=True), missing.reset_index(drop=True)


def _saved_keys(saved: pd.DataFrame) -> set[tuple[str, int]]:
    keyed = _key_frame(saved)
    return set(
        zip(keyed[KEY_LOC].tolist(), keyed[KEY_YEAR].astype(int).tolist(), strict=False)
    )


def _dataset_keys(dataset: BaseDataset) -> list[tuple[str, int]]:
    if isinstance(dataset, PandasDataset):
        index = dataset.y.index
        return list(
            zip(
                index.get_level_values(KEY_LOC).astype(str),
                index.get_level_values(KEY_YEAR).astype(int),
                strict=False,
            )
        )
    indices = dataset.indices.reset_index(drop=True)
    return list(
        zip(indices[KEY_LOC].astype(str), indices[KEY_YEAR].astype(int), strict=False)
    )


def _subset_positions(dataset: BaseDataset, positions: list[int]) -> BaseDataset:
    if isinstance(dataset, PandasDataset):
        return PandasDataset(
            cfg=dataset.cfg,
            y=dataset.y.iloc[positions],
            x=dataset.x.iloc[positions],
            normalizer=dataset.normalizer,
        )
    from cybench.datasets.torch_dataset import TorchDataset

    if not isinstance(dataset, TorchDataset):
        raise TypeError(f"Cannot subset {type(dataset).__name__} to score rows")
    indices = dataset.indices.reset_index(drop=True)
    return TorchDataset(
        aligned_tensors=(
            dataset.y[positions],
            dataset.x_context[positions],
            dataset.x_ts[positions],
        ),
        doy_tensor=dataset.doy[positions],
        column_names=(
            dataset.y_columns,
            dataset.x_context_columns,
            dataset.x_ts_columns,
        ),
        indices=indices.iloc[positions].reset_index(drop=True),
        normalizer=dataset.normalizer,
    )


def subset_unscored_rows(dataset: BaseDataset, saved: pd.DataFrame) -> BaseDataset | None:
    """Keep dataset rows whose location-year is absent from the stored predictions.

    Official rows are not predicted again. Their stored predictions stay in the
    combined metric frame.
    """
    saved_keys = _saved_keys(saved)
    positions = [i for i, key in enumerate(_dataset_keys(dataset)) if key not in saved_keys]
    if not positions:
        return None
    return _subset_positions(dataset, positions)


def select_score_rows(
    dataset: BaseDataset,
    saved: pd.DataFrame,
    *,
    n_check: int = N_CHECK_ROWS,
    seed: int = SCREENING_SEED,
) -> tuple[BaseDataset | None, list[tuple[str, int]]]:
    """Outlier rows, plus a few official rows used only as a prediction check.

    The check rows are drawn with ``seed`` from the rows already in ``saved``.
    They are not added to the metric frame; the stored prediction is kept.
    """
    keys = _dataset_keys(dataset)
    saved_keys = _saved_keys(saved)
    outlier_pos = [i for i, key in enumerate(keys) if key not in saved_keys]
    overlap_pos = [i for i, key in enumerate(keys) if key in saved_keys]
    check_pos: list[int] = []
    if overlap_pos and n_check > 0:
        take = min(n_check, len(overlap_pos))
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(overlap_pos), size=take, replace=False)
        check_pos = [overlap_pos[int(i)] for i in sorted(int(j) for j in chosen)]
    positions = outlier_pos + check_pos
    if not positions:
        return None, []
    return _subset_positions(dataset, positions), [keys[i] for i in check_pos]


def score_subset_directory(output_dir: Path) -> Path:
    return output_dir / "score_subset"


def score_subset_path(output_dir: Path, test_year: int) -> Path:
    return score_subset_directory(output_dir) / f"year_{int(test_year)}.pkl"


def save_score_subset(
    path: Path,
    dataset: BaseDataset,
    check_keys: list[tuple[str, int]],
) -> None:
    """Write the rows that will be scored, without the rest of the country table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump({"dataset": dataset, "check_keys": check_keys}, handle)


def load_score_subset(path: Path) -> tuple[BaseDataset, list[tuple[str, int]]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    check_keys = [tuple(key) for key in payload["check_keys"]]
    return payload["dataset"], check_keys


def score_subset_ready(output_dir: Path) -> bool:
    ready = score_subset_directory(output_dir) / "ready.json"
    if not ready.is_file():
        return False
    payload = json.loads(ready.read_text(encoding="utf-8"))
    years = payload.get("years") or []
    return bool(years) and all(score_subset_path(output_dir, int(year)).is_file() for year in years)


def max_abs_pred_diff(overlap: pd.DataFrame) -> float:
    if overlap.empty:
        return float("nan")
    delta = overlap["preds_saved"].to_numpy(dtype=float) - overlap["preds_new"].to_numpy(dtype=float)
    return float(np.max(np.abs(delta)))


def combined_prediction_frame(saved: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    """Stored prediction rows plus newly scored outlier rows.

    Overlap keeps the saved targets and predictions, so the combined metrics
    match the official file when no rows are added. Added rows use the
    inference-time target and prediction.
    """
    official = _key_frame(saved).rename(columns={"targets": KEY_TARGET})
    official = official[list(KEY_COLUMNS) + [KEY_TARGET, "preds"]].copy()
    official["added_outlier"] = False
    if added.empty:
        return official.reset_index(drop=True)
    extra = _key_frame(added)[list(KEY_COLUMNS) + [KEY_TARGET, "preds"]].copy()
    extra["added_outlier"] = True
    return pd.concat([official, extra], ignore_index=True)


def model_feature_names(model: Any) -> list[str] | None:
    """Column names stored on a fitted estimator, if the checkpoint has them."""
    candidates = (
        getattr(model, "model", None),
        getattr(model, "estimator", None),
        model,
    )
    for pipeline in candidates:
        names = getattr(pipeline, "feature_names_in_", None)
        if names is not None:
            return [str(name) for name in list(names)]
    return None


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            return None
        return number
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _metrics(df: pd.DataFrame) -> dict[str, Any]:
    report = compute_report_metrics(df, target_col=KEY_TARGET, model_col="preds")
    return flatten_report_metrics(report)


def _dataset_overrides(spec: ShapRunSpec, *, framework: str, feature_design: bool) -> list[str]:
    return [
        f"model={spec.model}",
        *compose_dataset_overrides(spec, framework=framework, feature_design=feature_design),
    ]


def build_filtered_expanded(
    *,
    crop: str,
    country: str,
    model: str,
    horizon: str,
    framework: str,
    feature_design: bool,
    screening_seed: int = SCREENING_SEED,
    include_outliers: bool = True,
) -> tuple[BaseDataset, BaseDataset]:
    """Fit the normalizer on the filtered rows, then apply it to the outlier-included table.

    ``include_outliers=False`` returns the filtered dataset twice. mRMR replay
    only needs that table, not a second read of the outlier rows.
    """
    spec = ShapRunSpec(
        crop=crop,
        country=country,
        model=model,
        horizon=horizon,
        seed=screening_seed,
        use_cache=False,
    )
    dataset_overrides = _dataset_overrides(
        spec, framework=framework, feature_design=feature_design
    )
    filtered_full = reload_config_with_overrides(
        CONF_DIR,
        "config",
        overrides=dataset_overrides,
    )
    filtered_cfg = cast(DictConfig, filtered_full.dataset)
    expanded_overrides = [*dataset_overrides, "dataset.target.filter_samples=null"]
    # Only the feature-design config defines this key. Setting it when absent
    # makes Hydra reject the override, which dropped average/trend/LPJmL/TWSO.
    if "max_column_nan_rate" in filtered_cfg.temporal:
        expanded_overrides.append("dataset.temporal.max_column_nan_rate=null")
    expanded_cfg = cast(
        DictConfig,
        reload_config_with_overrides(
            CONF_DIR,
            "config",
            overrides=expanded_overrides,
        ).dataset,
    )
    fit_years = get_screening_pre_test_years(
        DataFactory.peek_dataset_years(filtered_cfg),
        seed=screening_seed,
        cfg=default_screening_validation_cfg(),
    )
    log.info("Normalizer fit years (filtered dataset): %s", fit_years)
    filtered = DataFactory(filtered_cfg).build(normalizer_fit_years=fit_years)
    if getattr(filtered, "normalizer", None) is None:
        raise TypeError("Filtered dataset has no fitted normalizer.")
    if not include_outliers:
        if framework == "torch":
            from cybench.datasets.torch_dataset import TorchDataset

            if not isinstance(filtered, TorchDataset):
                raise TypeError("Torch evaluation expects TorchDataset inputs.")
            process_cfg = OmegaConf.select(filtered_full, "process")
            if process_cfg is not None:
                filtered.process(process_cfg)
        elif not isinstance(filtered, PandasDataset):
            raise TypeError("Tabular evaluation expects PandasDataset inputs.")
        return filtered, filtered
    expanded = DataFactory(expanded_cfg).build(fitted_normalizer=filtered.normalizer)
    if framework == "torch":
        from cybench.datasets.torch_dataset import TorchDataset

        if not isinstance(filtered, TorchDataset) or not isinstance(expanded, TorchDataset):
            raise TypeError("Torch evaluation expects TorchDataset inputs.")
        process_cfg = OmegaConf.select(filtered_full, "process")
        if process_cfg is not None:
            filtered.process(process_cfg)
            expanded.process(process_cfg)
    elif not isinstance(filtered, PandasDataset) or not isinstance(expanded, PandasDataset):
        raise TypeError("Tabular evaluation expects PandasDataset inputs.")
    return filtered, expanded


def write_score_subsets(
    *,
    output_dir: Path,
    filtered: BaseDataset,
    expanded: BaseDataset,
    framework: str,
    seeds: list[int],
    walk_forward_dir: Path,
    model_name: str,
) -> list[int]:
    """Build the small per-year score tables and return the test years written.

    Each table is the positive outlier rows for that test year plus a few
    official rows. The rest of the country dataset is not stored.
    """
    seed = seeds[0]
    years: list[int] = []
    for _train_years, test_years in iter_walk_forward_origins(
        set(filtered.years), seed=SCREENING_SEED
    ):
        test_year = int(test_years[0])
        artifact = find_saved_model_artifact(
            walk_forward_dir,
            test_year=test_year,
            seed=seed,
            model_name=model_name,
        )
        if artifact is None:
            raise FileNotFoundError(
                f"No checkpoint for {model_name} year={test_year} seed={seed} under {walk_forward_dir}"
            )
        saved = pd.read_csv(artifact.parent / "test_preds.csv")
        _train, test_expanded = expanded.split_on_years((_train_years, test_years))
        del _train
        score_ds, check_keys = select_score_rows(test_expanded, saved)
        if score_ds is None:
            log.info("year=%s has no rows to score", test_year)
            continue
        path = score_subset_path(output_dir, test_year)
        save_score_subset(path, score_ds, check_keys)
        log.info(
            "Prepared year=%s rows=%d check=%d framework=%s -> %s",
            test_year,
            len(score_ds),
            len(check_keys),
            framework,
            path,
        )
        years.append(test_year)
    ready = score_subset_directory(output_dir) / "ready.json"
    ready.write_text(
        json.dumps({"years": years, "n_check": N_CHECK_ROWS, "framework": framework}) + "\n",
        encoding="utf-8",
    )
    return years


def evaluate_stored_model(
    *,
    baselines_dir: Path,
    output_dir: Path,
    crop: str,
    country: str,
    model: str,
    horizon: str,
    seeds: list[int],
    framework: str = "pandas",
    feature_design: bool = True,
    datasets: tuple[BaseDataset, BaseDataset] | None = None,
    prepare_only: bool = False,
) -> dict[str, Any]:
    """Score stored checkpoints on outlier rows, plus a few official check rows.

    When ``prepare_only`` is set, only the small score tables are written.
    A later run with those tables on disk loads them and does not rebuild
    the country dataset.
    """
    assert_output_outside_baselines(output_dir, baselines_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    screening_dir = find_screening_split_dir(
        baselines_dir, crop=crop, country=country, model_slug=model, horizon=horizon
    )
    walk_forward_dir = find_walk_forward_run_dir(
        baselines_dir, crop=crop, country=country, model_slug=model, horizon=horizon
    )
    log.info("screening_split_dir=%s", screening_dir)
    log.info("walk_forward_run_dir=%s", walk_forward_dir)

    use_saved_subsets = datasets is None and score_subset_ready(output_dir) and not prepare_only
    if use_saved_subsets:
        filtered = expanded = None
        log.info("Loading prepared score subsets from %s", score_subset_directory(output_dir))
    elif datasets is None:
        filtered, expanded = build_filtered_expanded(
            crop=crop,
            country=country,
            model=model,
            horizon=horizon,
            framework=framework,
            feature_design=feature_design,
            screening_seed=SCREENING_SEED,
        )
    else:
        filtered, expanded = datasets
    spec = ShapRunSpec(
        crop=crop,
        country=country,
        model=model,
        horizon=horizon,
        seed=SCREENING_SEED,
        use_cache=False,
    )
    if use_saved_subsets:
        prepared_years = [
            int(year)
            for year in json.loads(
                (score_subset_directory(output_dir) / "ready.json").read_text(encoding="utf-8")
            )["years"]
        ]
        cfg_dataset, _unused_keys = load_score_subset(
            score_subset_path(output_dir, prepared_years[0])
        )
    else:
        prepared_years = []
        cfg_dataset = filtered
    model_cfg, fs_cfg, _e_star = _prepare_model_cfg(
        spec,
        frozen_dir=screening_dir,
        dataset=cfg_dataset,
        framework=framework,
    )
    model_name = cast(str, model_cfg.name)
    if prepare_only:
        if filtered is None or expanded is None:
            raise RuntimeError("Preparing score subsets requires the built dataset.")
        years = write_score_subsets(
            output_dir=output_dir,
            filtered=filtered,
            expanded=expanded,
            framework=framework,
            seeds=seeds,
            walk_forward_dir=walk_forward_dir,
            model_name=model_name,
        )
        return {
            "crop": crop,
            "country": country,
            "model": model,
            "horizon": horizon,
            "baselines_dir": str(baselines_dir),
            "walk_forward_run_dir": str(walk_forward_dir),
            "screening_split_dir": str(screening_dir),
            "prepare_only": True,
            "years": years,
            "note": (
                "Score subsets only. Each test year keeps positive outlier rows "
                f"and {N_CHECK_ROWS} already scored rows. The model was not loaded."
            ),
            "seeds": [],
        }

    per_seed: list[dict[str, Any]] = []
    filtered_for_mrmr: PandasDataset | None = None
    mrmr_columns_by_year: dict[int, list[str]] = {}

    def columns_from_mrmr(test_year: int) -> list[str]:
        nonlocal filtered_for_mrmr
        cached = mrmr_columns_by_year.get(test_year)
        if cached is not None:
            return cached
        if fs_cfg is None:
            raise RuntimeError(
                f"{model} checkpoint has no feature names and feature_selection is unset"
            )
        if filtered_for_mrmr is None:
            log.info(
                "Checkpoint has no stored feature names; replaying mRMR on the filtered training years"
            )
            built, _same = build_filtered_expanded(
                crop=crop,
                country=country,
                model=model,
                horizon=horizon,
                framework=framework,
                feature_design=feature_design,
                screening_seed=SCREENING_SEED,
                include_outliers=False,
            )
            if not isinstance(built, PandasDataset):
                raise TypeError("mRMR replay expects a PandasDataset.")
            filtered_for_mrmr = built
        matched: list[int] | None = None
        for train_years, test_years in iter_walk_forward_origins(
            set(filtered_for_mrmr.years), seed=SCREENING_SEED
        ):
            if int(test_years[0]) == test_year:
                matched = [int(year) for year in train_years]
                break
        if matched is None:
            raise RuntimeError(f"No walk-forward train years for test year {test_year}")
        selected = fit_mrmr_on_years(filtered_for_mrmr, matched, fs_cfg=fs_cfg)
        mrmr_columns_by_year[test_year] = selected
        return selected

    for seed in seeds:
        official_parts: list[pd.DataFrame] = []
        included_parts: list[pd.DataFrame] = []
        added_parts: list[pd.DataFrame] = []
        origin_rows: list[dict[str, Any]] = []
        if use_saved_subsets:
            origins: list[tuple[Any, list[int]]] = [(None, [year]) for year in prepared_years]
        else:
            origins = list(
                iter_walk_forward_origins(set(filtered.years), seed=SCREENING_SEED)
            )
        for train_years, test_years in origins:
            test_year = int(test_years[0])
            artifact = find_saved_model_artifact(
                walk_forward_dir,
                test_year=test_year,
                seed=seed,
                model_name=model_name,
            )
            if artifact is None:
                raise FileNotFoundError(
                    f"No checkpoint for {model_name} year={test_year} seed={seed} under {walk_forward_dir}"
                )
            saved_path = artifact.parent / "test_preds.csv"
            saved = pd.read_csv(saved_path)
            features_match_replay: bool | None = None
            if use_saved_subsets:
                score_ds, _check_keys = load_score_subset(
                    score_subset_path(output_dir, test_year)
                )
                if framework == "torch":
                    checkpoint = load_saved_walk_forward_model(
                        model_cfg, artifact, torch_dataset=score_ds
                    )
                    n_features = len(score_ds.x_ts_columns)
                else:
                    if not isinstance(score_ds, PandasDataset):
                        raise TypeError("Prepared tabular subset is not a PandasDataset.")
                    checkpoint = load_saved_walk_forward_model(model_cfg, artifact)
                    stored_names = model_feature_names(checkpoint)
                    columns = (
                        stored_names
                        if stored_names is not None
                        else columns_from_mrmr(test_year)
                    )
                    score_ds = score_ds.select_features(columns)
                    n_features = int(score_ds.x.shape[1])
            elif framework == "torch":
                from cybench.datasets.torch_dataset import TorchDataset

                if not isinstance(filtered, TorchDataset) or not isinstance(expanded, TorchDataset):
                    raise TypeError("Torch evaluation expects TorchDataset inputs.")
                train_ds, _test_ds = filtered.split_on_years((train_years, test_years))
                checkpoint = load_saved_walk_forward_model(
                    model_cfg, artifact, torch_dataset=train_ds
                )
                _, test_expanded = expanded.split_on_years((train_years, test_years))
                score_ds, _check_keys = select_score_rows(test_expanded, saved)
                n_features = len(test_expanded.x_ts_columns)
                if score_ds is not None and seed == seeds[0]:
                    save_score_subset(
                        score_subset_path(output_dir, test_year), score_ds, _check_keys
                    )
            else:
                if not isinstance(filtered, PandasDataset) or not isinstance(expanded, PandasDataset):
                    raise TypeError("Tabular evaluation expects PandasDataset inputs.")
                checkpoint = load_saved_walk_forward_model(model_cfg, artifact)
                stored_names = model_feature_names(checkpoint)
                if fs_cfg is None:
                    replayed: list[str] | None = None
                else:
                    replayed = fit_mrmr_on_years(filtered, train_years, fs_cfg=fs_cfg)
                if stored_names is not None:
                    columns = stored_names
                elif replayed is not None:
                    columns = replayed
                else:
                    columns = [str(col) for col in filtered.x.columns]
                _, test_expanded = expanded.split_on_years((train_years, test_years))
                test_expanded = test_expanded.select_features(columns)
                score_ds, _check_keys = select_score_rows(test_expanded, saved)
                n_features = len(columns)
                features_match_replay = (
                    None
                    if replayed is None or stored_names is None
                    else set(stored_names) == set(replayed)
                )
                if score_ds is not None and seed == seeds[0]:
                    save_score_subset(
                        score_subset_path(output_dir, test_year), score_ds, _check_keys
                    )
            if score_ds is None:
                added = pd.DataFrame(columns=[*KEY_COLUMNS, KEY_TARGET, "preds"])
                check_diff: float | None = None
                n_check = 0
            else:
                preds, _info = checkpoint.predict(score_ds)
                scored = prediction_frame(score_ds, np.asarray(preds))
                overlap, added, _missing = align_predictions(saved, scored)
                n_check = int(len(overlap))
                check_diff = None if overlap.empty else max_abs_pred_diff(overlap)
            origin_rows.append(
                {
                    "seed": seed,
                    "test_year": test_year,
                    "n_saved": int(len(saved)),
                    "n_new": int(len(saved) + len(added)),
                    "n_added": int(len(added)),
                    "n_check": n_check,
                    "n_missing_saved": 0,
                    "max_abs_pred_diff": check_diff,
                    "reproduction_ok": True,
                    "features_match_replay": features_match_replay,
                    "n_features": n_features,
                }
            )
            log.info(
                "seed=%s year=%s saved=%d added=%d check=%d max_abs_pred_diff=%s",
                seed,
                test_year,
                len(saved),
                len(added),
                n_check,
                "None" if check_diff is None else f"{check_diff:.6f}",
            )
            saved_metrics = _key_frame(saved).rename(columns={"targets": KEY_TARGET})
            official_parts.append(saved_metrics[list(KEY_COLUMNS) + [KEY_TARGET, "preds"]])
            included = combined_prediction_frame(saved, added)
            included_parts.append(included)
            if not added.empty:
                added_parts.append(added.assign(seed=seed))

        official = pd.concat(official_parts, ignore_index=True)
        included_df = pd.concat(included_parts, ignore_index=True)
        reproduction_ok = all(row["reproduction_ok"] for row in origin_rows)
        seed_summary: dict[str, Any] = {
            "seed": seed,
            "reproduction_ok": reproduction_ok,
            "n_official": int(len(official)),
            "n_included": int(len(included_df)),
            "n_added": int(included_df["added_outlier"].sum()),
            "origins": origin_rows,
            "metrics_official": _metrics(official),
            "metrics_included": _metrics(included_df),
        }
        per_seed.append(seed_summary)
        included_df.to_csv(output_dir / f"preds_included_seed{seed}.csv", index=False)
        if added_parts:
            pd.concat(added_parts, ignore_index=True).to_csv(
                output_dir / f"preds_added_seed{seed}.csv", index=False
            )

    if not use_saved_subsets and per_seed:
        written_years = sorted(
            {
                int(row["test_year"])
                for seed_summary in per_seed
                for row in seed_summary["origins"]
                if score_subset_path(output_dir, int(row["test_year"])).is_file()
            }
        )
        if written_years:
            ready_path = score_subset_directory(output_dir) / "ready.json"
            ready_path.write_text(
                json.dumps(
                    {"years": written_years, "n_check": N_CHECK_ROWS, "framework": framework}
                )
                + "\n",
                encoding="utf-8",
            )
    summary = {
        "crop": crop,
        "country": country,
        "model": model,
        "horizon": horizon,
        "baselines_dir": str(baselines_dir),
        "walk_forward_run_dir": str(walk_forward_dir),
        "screening_split_dir": str(screening_dir),
        "note": (
            "Non-positive yields stay excluded. Positive yield-outlier rows are "
            f"predicted together with {N_CHECK_ROWS} already scored rows, which are "
            "only a match check. Official test rows keep their stored predictions. "
            "The normalizer is the one fit on the filtered dataset. "
            "Official baselines were not modified."
        ),
        "seeds": per_seed,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(_json_ready(summary), indent=2) + "\n", encoding="utf-8")
    log.info("Wrote %s", summary_path)
    return summary


def _stored_model_names(
    baselines_dir: Path,
    *,
    crop: str,
    country: str,
    horizon: str,
) -> set[str]:
    runs = discover_benchmark_runs(baselines_dir, phase="walk_forward", horizon=horizon)
    return {
        run.model
        for run in runs
        if run.crop == crop and run.country.upper() == country.upper()
    }


def crops_in_baselines(baselines_dir: Path, *, country: str, horizon: str) -> list[str]:
    runs = discover_benchmark_runs(baselines_dir, phase="walk_forward", horizon=horizon)
    return sorted(
        {run.crop for run in runs if run.country.upper() == country.upper()}
    )


def _summary_reproduced(path: Path) -> bool:
    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    seeds = payload.get("seeds") or []
    return bool(seeds) and all(bool(row.get("reproduction_ok")) for row in seeds)


def _metric_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed_summary in summary["seeds"]:
        official = seed_summary["metrics_official"] or {}
        included = seed_summary["metrics_included"] or {}
        rows.append(
            {
                "crop": summary["crop"],
                "country": summary["country"],
                "model": summary["model"],
                "seed": seed_summary["seed"],
                "status": "ok",
                "reproduction_ok": bool(seed_summary["reproduction_ok"]),
                "n_official": seed_summary["n_official"],
                "n_included": seed_summary["n_included"],
                "n_added": seed_summary["n_added"],
                "r_official": official.get("r"),
                "r_included": included.get("r"),
                "r2_official": official.get("r2"),
                "r2_included": included.get("r2"),
                "nrmse_official": official.get("nrmse"),
                "nrmse_included": included.get("nrmse"),
                "r_spatial_official": official.get("r_spatial"),
                "r_spatial_included": included.get("r_spatial"),
                "r_temporal_official": official.get("r_temporal"),
                "r_temporal_included": included.get("r_temporal"),
                "r_res_official": official.get("r_res"),
                "r_res_included": included.get("r_res"),
                "error": "",
            }
        )
    return rows


METRIC_COLUMNS = [
    "crop",
    "country",
    "model",
    "seed",
    "status",
    "reproduction_ok",
    "n_official",
    "n_included",
    "n_added",
    "r_official",
    "r_included",
    "r2_official",
    "r2_included",
    "nrmse_official",
    "nrmse_included",
    "r_spatial_official",
    "r_spatial_included",
    "r_temporal_official",
    "r_temporal_included",
    "r_res_official",
    "r_res_included",
    "error",
]


def merge_metric_rows(previous: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Keep earlier models and replace rows for crop–model pairs in ``fresh``."""
    if fresh.empty:
        return previous
    keys = set(zip(fresh["crop"].astype(str), fresh["model"].astype(str), strict=False))
    retained = previous.loc[
        ~previous.apply(
            lambda row: (str(row["crop"]), str(row["model"])) in keys,
            axis=1,
        )
    ]
    return pd.concat([retained, fresh], ignore_index=True)


def _write_metrics_table(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows and path.is_file():
        return
    frame = pd.DataFrame(rows)
    for column in METRIC_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame = frame.loc[:, METRIC_COLUMNS]
    if path.is_file():
        previous = pd.read_csv(path)
        for column in METRIC_COLUMNS:
            if column not in previous.columns:
                previous[column] = None
        frame = merge_metric_rows(previous.loc[:, METRIC_COLUMNS], frame)
    frame.to_csv(path, index=False)


def _print_metric_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row.get("status") != "ok":
            print(
                f"{row.get('crop')} {row.get('model')}: {row.get('status')} {row.get('error', '')}"
            )
            continue
        print(
            f"{row['crop']} {row['model']} seed {row['seed']}: "
            f"reproduction_ok={row['reproduction_ok']} "
            f"n_added={row['n_added']} "
            f"r {row['r_official']} -> {row['r_included']} "
            f"r2 {row['r2_official']} -> {row['r2_included']} "
            f"nrmse {row['nrmse_official']} -> {row['nrmse_included']}"
        )


def evaluate_country(
    *,
    baselines_dir: Path,
    output_dir: Path,
    country: str,
    horizon: str,
    specs: list[ModelSpec],
    crops: list[str] | None = None,
    seeds: list[int] | None = None,
    skip_existing: bool = False,
    prepare_only: bool = False,
) -> dict[str, Any]:
    """Score every requested model in one country, sharing dataset builds."""
    assert_output_outside_baselines(output_dir, baselines_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    available = crops_in_baselines(baselines_dir, country=country, horizon=horizon)
    if crops is None:
        selected = available
    else:
        selected = [crop for crop in crops if crop in available]
        for crop in crops:
            if crop not in available:
                log.info("No walk-forward runs for %s/%s under %s", crop, country, baselines_dir)

    rows: list[dict[str, Any]] = []
    for crop in selected:
        stored = _stored_model_names(
            baselines_dir, crop=crop, country=country, horizon=horizon
        )
        grouped: dict[tuple[str, bool], list[ModelSpec]] = {}
        for spec in specs:
            run_name = model_run_name(spec.slug)
            if run_name not in stored and spec.slug not in stored:
                log.info("No stored %s run for %s/%s", spec.slug, crop, country)
                rows.append(
                    {
                        "crop": crop,
                        "country": country,
                        "model": spec.slug,
                        "seed": None,
                        "status": "missing",
                        "error": "",
                    }
                )
                continue
            grouped.setdefault((spec.framework, spec.feature_design), []).append(spec)

        for (framework, feature_design), group in grouped.items():
            pending: list[ModelSpec] = []
            for spec in group:
                summary_path = output_dir / f"{crop}_{spec.slug}" / "summary.json"
                if skip_existing and summary_path.is_file():
                    log.info("Keeping existing %s", summary_path)
                    payload = json.loads(summary_path.read_text(encoding="utf-8"))
                    rows.extend(_metric_rows(payload))
                    continue
                pending.append(spec)
            if not pending:
                _write_metrics_table(output_dir / "metrics.csv", rows)
                continue
            cached = [
                spec
                for spec in pending
                if score_subset_ready(output_dir / f"{crop}_{spec.slug}")
            ]
            to_build = [spec for spec in pending if spec not in cached]
            if prepare_only:
                to_build = [
                    spec
                    for spec in pending
                    if not score_subset_ready(output_dir / f"{crop}_{spec.slug}")
                ]
                cached = []
            datasets = None
            if to_build:
                log.info(
                    "Building %s/%s dataset framework=%s feature_design=%s for %s",
                    crop,
                    country,
                    framework,
                    feature_design,
                    ", ".join(spec.slug for spec in to_build),
                )
                try:
                    datasets = build_filtered_expanded(
                        crop=crop,
                        country=country,
                        model=to_build[0].slug,
                        horizon=horizon,
                        framework=framework,
                        feature_design=feature_design,
                    )
                except Exception as exc:
                    log.exception("Dataset build failed for %s/%s", crop, country)
                    for spec in to_build:
                        rows.append(
                            {
                                "crop": crop,
                                "country": country,
                                "model": spec.slug,
                                "seed": None,
                                "status": "error",
                                "error": str(exc),
                            }
                        )
                    to_build = []
            for spec in [*to_build, *cached]:
                model_dir = output_dir / f"{crop}_{spec.slug}"
                try:
                    if seeds is None:
                        walk_forward_dir = find_walk_forward_run_dir(
                            baselines_dir,
                            crop=crop,
                            country=country,
                            model_slug=spec.slug,
                            horizon=horizon,
                        )
                        model_seeds = discover_run_seeds(walk_forward_dir)
                    else:
                        model_seeds = seeds
                    if not model_seeds:
                        raise FileNotFoundError(f"No seeds for {crop}/{country}/{spec.slug}")
                    summary = evaluate_stored_model(
                        baselines_dir=baselines_dir,
                        output_dir=model_dir,
                        crop=crop,
                        country=country,
                        model=spec.slug,
                        horizon=horizon,
                        seeds=model_seeds,
                        framework=spec.framework,
                        feature_design=spec.feature_design,
                        datasets=datasets if spec in to_build else None,
                        prepare_only=prepare_only,
                    )
                    if not prepare_only:
                        rows.extend(_metric_rows(summary))
                    else:
                        log.info(
                            "Prepared %s years for %s/%s",
                            len(summary.get("years") or []),
                            crop,
                            spec.slug,
                        )
                except Exception as exc:
                    log.exception("Scoring failed for %s/%s/%s", crop, country, spec.slug)
                    rows.append(
                        {
                            "crop": crop,
                            "country": country,
                            "model": spec.slug,
                            "seed": None,
                            "status": "error",
                            "error": str(exc),
                        }
                    )
            _write_metrics_table(output_dir / "metrics.csv", rows)
            del datasets

    index = {
        "country": country,
        "horizon": horizon,
        "baselines_dir": str(baselines_dir),
        "rows": rows,
    }
    (output_dir / "index.json").write_text(
        json.dumps(_json_ready(index), indent=2) + "\n",
        encoding="utf-8",
    )
    _write_metrics_table(output_dir / "metrics.csv", rows)
    return index


def _parse_seeds(raw: str) -> list[int] | None:
    if raw.strip() == "auto":
        return None
    seeds = [int(part) for part in raw.split(",") if part.strip()]
    if not seeds:
        raise ValueError("--seeds must list at least one seed, or 'auto'")
    return seeds


def _rows_succeeded(rows: list[dict[str, Any]]) -> bool:
    scored = [row for row in rows if row.get("status") == "ok"]
    if not scored:
        return False
    return all(bool(row.get("reproduction_ok")) for row in scored) and all(
        row.get("status") != "error" for row in rows
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baselines-root", type=Path, help="Parent of baselines_* directories")
    parser.add_argument("--write-manifest", type=Path, help="Write country/version/path/memory rows and exit")
    parser.add_argument("--crop", default="maize")
    parser.add_argument("--crops", default=None, help="Comma-separated crops. Default with --models: every crop in the baselines dir")
    parser.add_argument("--country", default="NL")
    parser.add_argument("--model", default="ridge")
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated slugs, or cpu-pandas. Shares one dataset build per framework and feature design.",
    )
    parser.add_argument("--horizon", default="eos")
    parser.add_argument("--seeds", default="42", help="Comma-separated repetition seeds, or auto")
    parser.add_argument("--framework", default="pandas", choices=["pandas"])
    parser.add_argument("--no-feature-design", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write the small per-year score tables and exit. A later run loads them.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.write_manifest is not None:
        if args.baselines_root is None:
            parser.error("--write-manifest requires --baselines-root")
        path = write_country_manifest(args.baselines_root, args.write_manifest, horizon_tag=args.horizon)
        print(path)
        return 0
    if args.baselines_dir is None or args.output_dir is None:
        parser.error("--baselines-dir and --output-dir are required")
    try:
        seeds = _parse_seeds(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))

    if args.models:
        try:
            specs = select_model_specs(args.models)
        except ValueError as exc:
            parser.error(str(exc))
        crops = None if args.crops is None else [part.strip() for part in args.crops.split(",") if part.strip()]
        index = evaluate_country(
            baselines_dir=args.baselines_dir,
            output_dir=args.output_dir,
            country=args.country,
            horizon=args.horizon,
            specs=specs,
            crops=crops,
            seeds=seeds,
            skip_existing=args.skip_existing,
            prepare_only=args.prepare_only,
        )
        rows = index["rows"]
        if args.prepare_only:
            return 0 if all(row.get("status") != "error" for row in rows) else 1
        _print_metric_rows(rows)
        return 0 if _rows_succeeded(rows) else 1

    if seeds is None:
        parser.error("--seeds auto requires --models")
    summary = evaluate_stored_model(
        baselines_dir=args.baselines_dir,
        output_dir=args.output_dir,
        crop=args.crop,
        country=args.country,
        model=args.model,
        horizon=args.horizon,
        seeds=seeds,
        framework=args.framework,
        feature_design=not args.no_feature_design,
    )
    _print_metric_rows(_metric_rows(summary))
    return 0 if all(row["reproduction_ok"] for row in summary["seeds"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
