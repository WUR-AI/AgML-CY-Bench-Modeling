#!/usr/bin/env python3
"""Year-cluster Bayesian bootstrap for the published temporal correlation.

For each country the score is the mean, over seeds, of the median within-region
Pearson correlation (``r_temporal``). Each replicate reweights the test years
with one Dirichlet draw shared by every region and seed. Regions missing a year
renormalize the remaining weights. The reported interval is the 2.5th–97.5th
percentile of those replicates.

With ``--output-root``, the crop-level row is the median across countries of
the country scores. Year weights are drawn independently inside each country,
then the median is taken.

Example::

    poetry run python cybench/runs/analysis/temporal_year_bootstrap.py \\
        --output-root /lustre/backup/SHARED/AIN/agml/output --version 4 --horizon eos
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR, PATH_DATA_DIR
from cybench.datasets.yield_quality import (
    apply_yield_quality_filter,
    filter_samples_from_target,
)
from cybench.evaluation.temporal_bootstrap import (
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    bayesian_bootstrap_temporal_r,
)

TABLE1_MODELS: dict[str, list[str]] = {
    "maize": ["trend", "lpjml_bc", "random_forest", "tabicl", "transformer_lf"],
    "wheat": ["trend", "lpjml_bc", "xgboost", "tabdpt", "tst_lf"],
}
PAPER_COUNTRIES: dict[str, set[str]] = {
    "maize": {
        "AO", "AR", "AT", "BE", "BF", "BG", "BR", "CN", "CZ", "DE", "DK", "EL",
        "ES", "ET", "FR", "HR", "HU", "IN", "IT", "LS", "LT", "MG", "ML", "MZ",
        "NE", "NL", "PL", "PT", "RO", "SE", "SK", "SN", "TD", "US", "ZA", "ZM",
    },
    "wheat": {
        "AR", "AT", "AU", "BE", "BG", "BR", "CN", "CZ", "DE", "DK", "EE", "EL",
        "ES", "FI", "FR", "HR", "HU", "IN", "IT", "LT", "LV", "NL", "PL", "PT",
        "RO", "SE", "US",
    },
}
DISPLAY = {
    "trend": "Trend",
    "lpjml_bc": "LPJmL",
    "random_forest": "RF",
    "tabicl": "TabICL",
    "transformer_lf": "Transformer",
    "xgboost": "XGBoost",
    "tabdpt": "TabDPT",
    "tst_lf": "TST",
}
_PAPER_DIR_RE = re.compile(
    r"^paper_walk_forward_(?P<country>[a-z]{2})_(?P<horizon>eos|mid|qtr|early)_v(?P<version>\d+)$"
)


def _discover_run_seeds(run_dir: Path) -> list[int]:
    seeds: set[int] = set()
    for split_dir in run_dir.iterdir():
        if not split_dir.is_dir() or not re.fullmatch(r"\d{4}", split_dir.name):
            continue
        for child in split_dir.iterdir():
            if child.is_dir() and child.name.isdigit() and (child / "test_preds.csv").is_file():
                seeds.add(int(child.name))
    return sorted(seeds)


def _load_seed_frame(run_dir: Path, seed: int) -> pd.DataFrame | None:
    parts: list[pd.DataFrame] = []
    for split_dir in sorted(run_dir.iterdir()):
        if not split_dir.is_dir() or not re.fullmatch(r"\d{4}", split_dir.name):
            continue
        pred_path = split_dir / str(seed) / "test_preds.csv"
        if not pred_path.is_file():
            continue
        raw = pd.read_csv(pred_path)
        if "targets" not in raw.columns or "preds" not in raw.columns:
            continue
        out = raw.rename(columns={"targets": KEY_TARGET, "preds": "preds"})
        if KEY_YEAR not in out.columns and "year" in out.columns:
            out = out.rename(columns={"year": KEY_YEAR})
        if KEY_LOC not in out.columns and "adm_id" in out.columns:
            out = out.rename(columns={"adm_id": KEY_LOC})
        keep = [c for c in (KEY_LOC, KEY_YEAR, KEY_TARGET, "preds") if c in out.columns]
        parts.append(out.loc[:, keep])
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def _load_seed_frames(
    run_dir: Path,
    crop: str,
    country: str,
    data_dir: Path,
    flags: list[str] | None,
) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for seed in _discover_run_seeds(run_dir):
        df = _load_seed_frame(run_dir, seed)
        if df is None or df.empty:
            continue
        if flags:
            df, _ = apply_yield_quality_filter(
                df,
                crop,
                country,
                data_dir=data_dir,
                quality_flags=flags,
            )
        frames.append(df)
    return frames


def _summary_paths(output_root: Path, *, version: int, horizon: str) -> list[Path]:
    paths: list[Path] = []
    for entry in sorted(output_root.iterdir()):
        if not entry.is_dir():
            continue
        match = _PAPER_DIR_RE.match(entry.name)
        if match is None:
            continue
        if match.group("horizon") != horizon or int(match.group("version")) != version:
            continue
        summary = entry / "walk_forward_summary.csv"
        if summary.is_file():
            paths.append(summary)
    return paths


def _result_row(result, *, crop: str, country: str, model: str, run_dir: Path, stored: float | None) -> dict:
    return {
        "crop": crop,
        "country": country,
        "model": model,
        "display": DISPLAY.get(model, model),
        "run_dir": str(run_dir),
        "observed": result.observed,
        "stored_r_temporal": stored,
        "q025": result.ci_low,
        "q50": result.quantile(0.50),
        "q975": result.ci_high,
        "n_boot": result.n_boot,
        "n_seeds": result.n_seeds,
        "n_years": int(len(result.years)),
        "years": ",".join(str(int(year)) for year in result.years),
        "n_finite": int(np.isfinite(result.replicates).sum()),
    }


def _jobs_from_output_root(args: argparse.Namespace) -> list[tuple[Path, str, str, str, float | None]]:
    paths = _summary_paths(args.output_root, version=args.version, horizon=args.horizon)
    if not paths:
        raise SystemExit(f"No {args.horizon} v{args.version} summaries under {args.output_root}")
    summary = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    selected: list[tuple[Path, str, str, str, float | None]] = []
    for crop, models in TABLE1_MODELS.items():
        if args.crops and crop not in args.crops:
            continue
        for model in models:
            rows = summary[(summary["crop"] == crop) & (summary["model"] == model)]
            if "horizon" in rows.columns:
                horizon = rows["horizon"].astype(str)
                rows = rows[horizon.isin([args.horizon, "nan", ""]) | rows["horizon"].isna()]
            for row in rows.itertuples(index=False):
                if str(row.country) not in PAPER_COUNTRIES[crop]:
                    continue
                stored = float(row.r_temporal) if hasattr(row, "r_temporal") else None
                selected.append((Path(str(row.run_dir)), crop, str(row.country), model, stored))
    return selected


def _jobs_from_dirs(run_dirs: list[Path]) -> list[tuple[Path, str, str, str, float | None]]:
    from cybench.runs.analysis.benchmark_run_catalog import parse_benchmark_run_dir

    jobs = []
    for run_dir in run_dirs:
        run = parse_benchmark_run_dir(run_dir.name, run_dir)
        if run is None:
            raise SystemExit(f"Cannot parse crop, country, and model from {run_dir.name}")
        jobs.append((run_dir, run.crop, run.country, run.model, None))
    return jobs


def run(args: argparse.Namespace) -> None:
    if args.run_dir and args.output_root is not None:
        raise SystemExit("Pass either --run-dir or --output-root")
    if args.run_dir:
        jobs = _jobs_from_dirs(args.run_dir)
    elif args.output_root is not None:
        jobs = _jobs_from_output_root(args)
    else:
        raise SystemExit("Pass --run-dir or --output-root")

    flags = None if args.no_qc else filter_samples_from_target()
    data_dir = Path(args.data_dir)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    replicate_rows: list[dict] = []
    by_crop_model: dict[tuple[str, str], list[np.ndarray]] = {}
    observed_by_crop_model: dict[tuple[str, str], list[float]] = {}

    print(f"[PLAN] {len(jobs)} country-model runs", flush=True)
    for i, (run_dir, crop, country, model, stored) in enumerate(jobs, start=1):
        print(f"[RUN {i}/{len(jobs)}] {crop} {country} {model}", flush=True)
        frames = _load_seed_frames(run_dir, crop, country, data_dir, flags)
        if not frames:
            print(f"[SKIP] {crop} {country} {model}: no predictions", flush=True)
            continue
        result = bayesian_bootstrap_temporal_r(
            frames,
            KEY_TARGET,
            "preds",
            n_boot=args.n_boot,
            seed=args.seed,
            rng=rng,
        )
        if stored is not None and not np.isclose(result.observed, stored, rtol=0.0, atol=5e-4, equal_nan=True):
            print(
                f"[WARN] {crop} {country} {model}: recomputed={result.observed:.6f} "
                f"stored={stored:.6f}",
                flush=True,
            )
        rows.append(
            _result_row(
                result,
                crop=crop,
                country=country,
                model=model,
                run_dir=run_dir,
                stored=stored,
            )
        )
        for draw, value in enumerate(result.replicates):
            replicate_rows.append(
                {
                    "crop": crop,
                    "country": country,
                    "model": model,
                    "draw": draw,
                    "temporal_r": value,
                }
            )
        by_crop_model.setdefault((crop, model), []).append(result.replicates)
        observed_by_crop_model.setdefault((crop, model), []).append(result.observed)
        print(
            f"  observed={result.observed:.3f} "
            f"interval=[{result.ci_low:.3f}, {result.ci_high:.3f}]",
            flush=True,
        )

    if args.output_root is not None:
        for (crop, model), vectors in by_crop_model.items():
            stacked = np.vstack(vectors)
            crop_draws = np.nanmedian(stacked, axis=0)
            observed = float(np.nanmedian(observed_by_crop_model[(crop, model)]))
            finite = crop_draws[np.isfinite(crop_draws)]
            rows.append(
                {
                    "crop": crop,
                    "country": "median",
                    "model": model,
                    "display": DISPLAY.get(model, model),
                    "run_dir": "",
                    "observed": observed,
                    "stored_r_temporal": float("nan"),
                    "q025": float(np.quantile(finite, 0.025)) if finite.size else float("nan"),
                    "q50": float(np.quantile(finite, 0.50)) if finite.size else float("nan"),
                    "q975": float(np.quantile(finite, 0.975)) if finite.size else float("nan"),
                    "n_boot": args.n_boot,
                    "n_seeds": "",
                    "n_years": "",
                    "years": "",
                    "n_finite": int(finite.size),
                }
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "temporal_year_bootstrap.csv", index=False)
    pd.DataFrame(replicate_rows).to_csv(
        out_dir / "temporal_year_bootstrap_replicates.csv", index=False
    )
    print(summary.to_string(index=False), flush=True)
    print(f"[DONE] wrote {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--version", type=int, default=4)
    parser.add_argument("--horizon", default="eos")
    parser.add_argument("--data-dir", type=Path, default=Path(PATH_DATA_DIR))
    parser.add_argument("--out-dir", type=Path, default=Path("output/temporal_year_bootstrap"))
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--crops", nargs="*", default=None)
    parser.add_argument("--no-qc", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
