#!/usr/bin/env python3
"""Pool walk-forward yearly predictions and compute report metrics.

The experiment runner scores each forecast year on its own. Temporal and
anomaly skill need several years per region, so they are undefined on a
single-year split. This command concatenates ``<year>/<seed>/test_preds.csv``
across a walk-forward Hydra run and calls ``compute_report_metrics``.

Typical workflow::

    poetry run python cybench/runs/score_walk_forward.py \\
        ../output/baselines/<walk_forward_run>
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from warnings import warn
from typing import Any, cast

import pandas as pd
from omegaconf import OmegaConf

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.evaluation.aggregated_metrics import (
    compute_report_metrics,
    format_report_metrics,
)

_YEAR_DIR = re.compile(r"\d{4}")


def model_column_from_run(run_dir: Path) -> str:
    hydra_cfg = run_dir / ".hydra" / "config.yaml"
    if hydra_cfg.exists():
        cfg = OmegaConf.load(hydra_cfg)
        target = OmegaConf.select(cfg, "model._target_")
        if isinstance(target, str) and target:
            return target.rsplit(".", 1)[-1]
    return "preds"


def discover_run_seeds(run_dir: Path) -> list[int]:
    seeds: set[int] = set()
    for split_dir in run_dir.iterdir():
        if not split_dir.is_dir() or not _YEAR_DIR.fullmatch(split_dir.name):
            continue
        for child in split_dir.iterdir():
            if child.is_dir() and child.name.isdigit() and (child / "test_preds.csv").exists():
                seeds.add(int(child.name))
    return sorted(seeds)


def load_pooled_predictions(run_dir: Path, *, seed: int, model_col: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for split_dir in sorted(run_dir.iterdir()):
        if not split_dir.is_dir() or not _YEAR_DIR.fullmatch(split_dir.name):
            continue
        pred_path = split_dir / str(seed) / "test_preds.csv"
        if not pred_path.exists():
            continue
        raw = pd.read_csv(pred_path)
        if "targets" not in raw.columns or "preds" not in raw.columns:
            raise ValueError(f"{pred_path} is missing targets/preds columns")
        out = raw.rename(columns={"targets": KEY_TARGET, "preds": model_col})
        keep = [c for c in (KEY_LOC, KEY_YEAR, KEY_TARGET, model_col) if c in out.columns]
        missing = [c for c in (KEY_LOC, KEY_YEAR, KEY_TARGET, model_col) if c not in keep]
        if missing:
            raise ValueError(f"{pred_path} is missing columns: {missing}")
        frames.append(cast(pd.DataFrame, out.loc[:, keep]))
    if not frames:
        raise ValueError(f"No walk-forward predictions for seed {seed} in {run_dir}")
    return pd.concat(frames, ignore_index=True)


def _mean_metrics(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    if len(per_seed) == 1:
        return per_seed[0]

    def _merge(values: list[Any]) -> Any:
        first = values[0]
        if isinstance(first, dict):
            return {key: _merge([item[key] for item in values]) for key in first}
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            series = pd.Series(values, dtype=float)
            return float(series.mean())
        return first

    return cast(dict[str, Any], _merge(per_seed))


def score_walk_forward_run(
    run_dir: Path | str,
    *,
    seed: int | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Walk-forward run directory not found: {root}")

    seeds = discover_run_seeds(root)
    if not seeds:
        raise ValueError(f"No walk-forward predictions found in {root}")
    if seed is not None:
        if seed not in seeds:
            raise ValueError(f"Seed {seed} not found in {root}; available seeds: {seeds}")
        seeds = [seed]

    plan_path = root / "walk_forward_plan.yaml"
    if plan_path.is_file():
        plan = OmegaConf.load(plan_path)
        years = sorted(set(plan.years))
        expected_seeds = sorted(set(seeds) | set(plan.seeds)) if seed is None else seeds
    else:
        years = sorted(
            int(path.name) for path in root.iterdir()
            if path.is_dir() and _YEAR_DIR.fullmatch(path.name)
        )
        expected_seeds = seeds

    missing = [
        f"{year}/{run_seed}" for year in years for run_seed in expected_seeds
        if not (root / str(year) / str(run_seed) / "test_preds.csv").is_file()
    ]
    if missing:
        message = f"Missing walk-forward predictions for year/seed: {', '.join(missing)}"
        if not allow_partial:
            raise ValueError(f"{message}. Pass --allow-partial to score available predictions.")
        warn(message, stacklevel=2)

    model_col = model_column_from_run(root)
    by_seed: dict[int, dict[str, Any]] = {}
    pooled_by_seed: dict[int, pd.DataFrame] = {}
    for run_seed in seeds:
        pooled = load_pooled_predictions(root, seed=run_seed, model_col=model_col)
        pooled_by_seed[run_seed] = pooled
        by_seed[run_seed] = compute_report_metrics(
            pooled, target_col=KEY_TARGET, model_col=model_col
        )

    summary = _mean_metrics([by_seed[s] for s in seeds])
    return {
        "run_dir": str(root),
        "model_col": model_col,
        "seeds": seeds,
        "metrics": summary,
        "by_seed": by_seed,
        "pooled": pooled_by_seed,
    }


def write_score_outputs(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_dir": result["run_dir"],
        "model_col": result["model_col"],
        "seeds": result["seeds"],
        "metrics": result["metrics"],
    }
    if len(result["seeds"]) > 1:
        payload["by_seed"] = {str(seed): metrics for seed, metrics in result["by_seed"].items()}
    OmegaConf.save(OmegaConf.create(payload), output_dir / "walk_forward_metrics.yaml")

    pooled_frames = []
    for seed, frame in result["pooled"].items():
        out = frame.copy()
        out["seed"] = seed
        pooled_frames.append(out)
    pd.concat(pooled_frames, ignore_index=True).to_csv(
        output_dir / "walk_forward_preds.csv", index=False
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pool walk-forward yearly predictions and compute report metrics."
    )
    parser.add_argument("run_dir", type=Path, help="Walk-forward Hydra run directory")
    parser.add_argument("--seed", type=int, default=None, help="Score one seed only")
    parser.add_argument("--allow-partial", action="store_true", help="Score available years and seeds")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write metrics and pooled predictions (default: run_dir)",
    )
    args = parser.parse_args(argv)

    result = score_walk_forward_run(args.run_dir, seed=args.seed, allow_partial=args.allow_partial)
    output_dir = args.output_dir or Path(args.run_dir)
    write_score_outputs(result, output_dir)
    print(format_report_metrics(result["metrics"]))
    print(f"Wrote {output_dir / 'walk_forward_metrics.yaml'}")
    print(f"Wrote {output_dir / 'walk_forward_preds.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
