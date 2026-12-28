#!/usr/bin/env python3
"""Paired year-bootstrap of differences between temporal scores.

Within each country, one Dirichlet draw reweights the test years and is applied
to every model. The crop-level score remains the median of the country scores.
For each pair, a replicate is the difference of those two medians on the same
draw, so the interval is for the model comparison rather than for each model
alone.

Example::

    poetry run python cybench/runs/analysis/temporal_paired_bootstrap.py \\
        --output-root /lustre/backup/SHARED/AIN/agml/output --version 4 --horizon eos
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cybench.config import PATH_DATA_DIR
from cybench.datasets.yield_quality import filter_samples_from_target
from cybench.evaluation.temporal_bootstrap import (
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    bayesian_bootstrap_paired_models,
    crop_level_paired_differences,
)
from cybench.runs.analysis.temporal_year_bootstrap import (
    DISPLAY,
    TABLE1_MODELS,
    _jobs_from_output_root,
    _load_seed_frames,
)


def _model_order(crop: str) -> list[str]:
    return list(TABLE1_MODELS[crop])


def run(args: argparse.Namespace) -> None:
    jobs = _jobs_from_output_root(args)
    grouped: dict[tuple[str, str], list[tuple[Path, str, str, str, float | None]]] = {}
    for job in jobs:
        grouped.setdefault((job[1], job[2]), []).append(job)

    flags = None if args.no_qc else filter_samples_from_target()
    data_dir = Path(args.data_dir)
    rng = np.random.default_rng(args.seed)
    country_replicates: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    country_observed: dict[str, dict[str, dict[str, float]]] = {}
    country_rows: list[dict] = []

    print(f"[PLAN] {len(grouped)} countries", flush=True)
    for i, (crop, country) in enumerate(sorted(grouped), start=1):
        print(f"[RUN {i}/{len(grouped)}] {crop} {country}", flush=True)
        model_frames = {}
        stored: dict[str, float | None] = {}
        order = {name: pos for pos, name in enumerate(_model_order(crop))}
        for run_dir, _crop, _country, model, stored_r in sorted(
            grouped[(crop, country)],
            key=lambda job: order.get(job[3], len(order)),
        ):
            frames = _load_seed_frames(run_dir, crop, country, data_dir, flags)
            if not frames:
                print(f"[SKIP] {crop} {country} {model}: no predictions", flush=True)
                continue
            model_frames[model] = frames
            stored[model] = stored_r
        if len(model_frames) < 2:
            print(f"[SKIP] {crop} {country}: fewer than two models", flush=True)
            continue
        results = bayesian_bootstrap_paired_models(
            model_frames,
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
            stored_r = stored.get(model)
            if stored_r is not None and not np.isclose(
                result.observed, stored_r, rtol=0.0, atol=5e-4, equal_nan=True
            ):
                print(
                    f"[WARN] {crop} {country} {model}: recomputed={result.observed:.6f} "
                    f"stored={stored_r:.6f}",
                    flush=True,
                )
            country_rows.append(
                {
                    "crop": crop,
                    "country": country,
                    "model": model,
                    "display": DISPLAY.get(model, model),
                    "observed": result.observed,
                    "stored_r_temporal": stored_r if stored_r is not None else float("nan"),
                    "q025": result.ci_low,
                    "q975": result.ci_high,
                    "n_boot": result.n_boot,
                    "n_years": int(len(result.years)),
                }
            )
            print(
                f"  {DISPLAY.get(model, model)} observed={result.observed:.3f} "
                f"interval=[{result.ci_low:.3f}, {result.ci_high:.3f}]",
                flush=True,
            )

    difference_rows: list[dict] = []
    replicate_rows: list[dict] = []
    for crop, replicates_by_country in country_replicates.items():
        pairs = [
            (left, right)
            for left, right in (
                (a, b)
                for i, a in enumerate(_model_order(crop))
                for b in _model_order(crop)[i + 1 :]
            )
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
                    "observed_a": float(
                        np.nanmedian(
                            [
                                country_observed[crop][country][diff.model_a]
                                for country in replicates_by_country
                                if diff.model_a in country_observed[crop][country]
                                and diff.model_b in country_observed[crop][country]
                            ]
                        )
                    ),
                    "observed_b": float(
                        np.nanmedian(
                            [
                                country_observed[crop][country][diff.model_b]
                                for country in replicates_by_country
                                if diff.model_a in country_observed[crop][country]
                                and diff.model_b in country_observed[crop][country]
                            ]
                        )
                    ),
                    "delta": diff.observed,
                    "q025": diff.ci_low,
                    "q50": diff.quantile(0.50),
                    "q975": diff.ci_high,
                    "frac_positive": diff.frac_positive,
                    "excludes_zero": diff.excludes_zero,
                    "n_boot": args.n_boot,
                }
            )
            for draw, value in enumerate(diff.replicates):
                replicate_rows.append(
                    {
                        "crop": crop,
                        "model_a": diff.model_a,
                        "model_b": diff.model_b,
                        "draw": draw,
                        "delta": value,
                    }
                )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    differences = pd.DataFrame(difference_rows)
    differences.to_csv(out_dir / "temporal_paired_differences.csv", index=False)
    pd.DataFrame(country_rows).to_csv(
        out_dir / "temporal_paired_country.csv", index=False
    )
    pd.DataFrame(replicate_rows).to_csv(
        out_dir / "temporal_paired_difference_replicates.csv", index=False
    )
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
    print(f"[DONE] wrote {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--version", type=int, default=4)
    parser.add_argument("--horizon", default="eos")
    parser.add_argument("--data-dir", type=Path, default=Path(PATH_DATA_DIR))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("output/temporal_paired_bootstrap")
    )
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--crops", nargs="*", default=None)
    parser.add_argument("--no-qc", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
