#!/usr/bin/env python3
"""Paired year-bootstrap using the dashboard's lowest-seed prediction series.

The published temporal score averages per-seed correlations. The dashboard map
stores one series per model, the lowest seed written at collect time. This
script reweights those series. Within a country, every model shares one
Dirichlet draw on the test years. The crop score is the median across
countries, and each replicate is the difference of two such medians.

Example::

    poetry run python cybench/runs/analysis/temporal_paired_from_dashboard.py \\
        --dashboard-root ../AgML-CY-Bench-dashboard
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.evaluation.temporal_bootstrap import (
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    bayesian_bootstrap_paired_models,
    crop_level_paired_differences,
)
from cybench.runs.analysis.temporal_year_bootstrap import (
    DISPLAY,
    PAPER_COUNTRIES,
    TABLE1_MODELS,
)


def extract_js_assignment(html: str, name: str):
    marker = f"const {name} = "
    start = html.find(marker)
    if start < 0:
        return None
    payload = html[start + len(marker) :]
    data, _ = json.JSONDecoder().raw_decode(payload)
    return data


def frames_from_map_dataset(
    dataset: dict,
    models: list[str],
) -> dict[str, pd.DataFrame]:
    """Long prediction frames aligned on region-years present for both sides."""
    actual_by_year = dataset.get("actual_by_year") or {}
    models_by_year = dataset.get("models_by_year") or {}
    frames: dict[str, pd.DataFrame] = {}
    for model in models:
        by_year = models_by_year.get(model)
        if not by_year:
            continue
        rows: list[dict] = []
        for year, predicted in by_year.items():
            observed = actual_by_year.get(str(year), {})
            for loc, yhat in predicted.items():
                y = observed.get(loc)
                if y is None or yhat is None:
                    continue
                rows.append(
                    {
                        KEY_LOC: str(loc),
                        KEY_YEAR: int(year),
                        KEY_TARGET: float(y),
                        "preds": float(yhat),
                    }
                )
        if rows:
            frames[model] = pd.DataFrame(rows)
    return frames


def dashboard_temporal_r(records: list[dict], dataset: str, model: str) -> float | None:
    for rec in records:
        if (
            rec.get("dataset") == dataset
            and rec.get("model") == model
            and rec.get("view") == "temporal"
            and rec.get("metric") == "r"
        ):
            value = rec.get("value")
            if value is None:
                return None
            return float(value)
    return None


def _country_pages(dashboard_root: Path) -> list[tuple[str, Path]]:
    pages: list[tuple[str, Path]] = []
    for page in sorted(dashboard_root.glob("*_walk_forward_eos_v4/dashboard.html")):
        country = page.parent.name.split("_", 1)[0].upper()
        pages.append((country, page))
    return pages


def run(args: argparse.Namespace) -> None:
    dashboard_root = Path(args.dashboard_root)
    rng = np.random.default_rng(args.seed)
    country_replicates: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    country_observed: dict[str, dict[str, dict[str, float]]] = {}
    country_rows: list[dict] = []

    pages = _country_pages(dashboard_root)
    if not pages:
        raise SystemExit(f"No end-of-season dashboard pages under {dashboard_root}")
    print(f"[PLAN] {len(pages)} country pages", flush=True)

    for i, (country, page) in enumerate(pages, start=1):
        html = page.read_text(encoding="utf-8")
        map_data = extract_js_assignment(html, "MAP_DATA") or {}
        records = extract_js_assignment(html, "DATA") or []
        datasets = map_data.get("datasets") or {}
        print(f"[RUN {i}/{len(pages)}] {country}", flush=True)
        for crop, models in TABLE1_MODELS.items():
            if country not in PAPER_COUNTRIES[crop]:
                continue
            dataset_key = f"{crop}_{country}"
            dataset = datasets.get(dataset_key)
            if not dataset:
                print(f"[SKIP] {crop} {country}: no map dataset", flush=True)
                continue
            frames = frames_from_map_dataset(dataset, models)
            if len(frames) < 2:
                print(f"[SKIP] {crop} {country}: fewer than two models", flush=True)
                continue
            results = bayesian_bootstrap_paired_models(
                frames,
                n_boot=args.n_boot,
                seed=args.seed,
                rng=rng,
            )
            country_replicates.setdefault(crop, {})[country] = {
                model: result.replicates for model, result in results.items()
            }
            country_observed.setdefault(crop, {})[country] = {
                model: result.observed for model, result in results.items()
            }
            for model, result in results.items():
                published = dashboard_temporal_r(records, dataset_key, model)
                country_rows.append(
                    {
                        "crop": crop,
                        "country": country,
                        "model": model,
                        "display": DISPLAY.get(model, model),
                        "observed_lowest_seed": result.observed,
                        "dashboard_mean_over_seeds": published,
                        "q025": result.ci_low,
                        "q975": result.ci_high,
                        "n_boot": result.n_boot,
                        "n_years": int(len(result.years)),
                    }
                )

    difference_rows: list[dict] = []
    for crop, replicates_by_country in country_replicates.items():
        order = TABLE1_MODELS[crop]
        pairs = [
            (left, right)
            for i, left in enumerate(order)
            for right in order[i + 1 :]
        ]
        for diff in crop_level_paired_differences(
            replicates_by_country,
            country_observed[crop],
            pairs=pairs,
        ):
            difference_rows.append(
                {
                    "crop": crop,
                    "model_a": diff.model_a,
                    "model_b": diff.model_b,
                    "display_a": DISPLAY.get(diff.model_a, diff.model_a),
                    "display_b": DISPLAY.get(diff.model_b, diff.model_b),
                    "comparison": (
                        f"{DISPLAY.get(diff.model_a, diff.model_a)} − "
                        f"{DISPLAY.get(diff.model_b, diff.model_b)}"
                    ),
                    "n_countries": diff.n_countries,
                    "delta": diff.observed,
                    "q025": diff.ci_low,
                    "q50": diff.quantile(0.50),
                    "q975": diff.ci_high,
                    "frac_positive": diff.frac_positive,
                    "excludes_zero": diff.excludes_zero,
                    "n_boot": args.n_boot,
                    "source": "dashboard_lowest_seed",
                }
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    countries = pd.DataFrame(country_rows)
    differences = pd.DataFrame(difference_rows)
    countries.to_csv(out_dir / "temporal_paired_country.csv", index=False)
    differences.to_csv(out_dir / "temporal_paired_differences.csv", index=False)
    if not differences.empty:
        shown = differences[
            [
                "crop",
                "comparison",
                "n_countries",
                "delta",
                "q025",
                "q975",
                "frac_positive",
                "excludes_zero",
            ]
        ]
        print(shown.to_string(index=False), flush=True)
    if not countries.empty:
        gap = (
            countries["observed_lowest_seed"] - countries["dashboard_mean_over_seeds"]
        ).abs()
        print(
            f"[CHECK] median |lowest seed − mean over seeds| = {float(gap.median()):.4f}",
            flush=True,
        )
    print(f"[DONE] wrote {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dashboard-root",
        type=Path,
        default=Path("/home/michiel/WUR/AgML-CY-Bench-dashboard"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/temporal_paired_bootstrap_dashboard"),
    )
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
