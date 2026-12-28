#!/usr/bin/env python3
"""Permutation null for the published median temporal correlation.

For each country the observed score is the mean, over seeds, of the median
within-region Pearson correlation. That is the ``r_temporal`` column of
``walk_forward_summary.csv``. The null shuffles predicted yields inside each
region, independently for each seed, and applies the same average.

The crop-level statistic is then the median of those country scores, which is
the temporal column of Table 1. Each null draw takes that median after the
within-region shuffles.

Example::

    poetry run python cybench/runs/analysis/temporal_permutation_null.py \\
        --output-root /lustre/backup/SHARED/AIN/agml/output \\
        --version 4 --horizon eos \\
        --out-dir output/temporal_permutation_null
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cybench.config import KEY_TARGET, PATH_DATA_DIR
from cybench.datasets.yield_quality import (
    apply_yield_quality_filter,
    filter_samples_from_target,
)
from cybench.evaluation.temporal_null import (
    DEFAULT_N_PERM,
    DEFAULT_SEED,
    permutation_null_temporal_r,
)
from cybench.runs.analysis.collect_walk_forward_results import (
    _load_split_preds,
    discover_run_seeds,
    resolve_model_column,
)
from cybench.runs.analysis.global_insights_lib import discover_summary_tables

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


def _load_seed_frames(run_dir: Path, model: str, crop: str, country: str, data_dir: Path, flags: list[str] | None):
    model_col = resolve_model_column(run_dir, model)
    frames = []
    for seed in discover_run_seeds(run_dir):
        df = _load_split_preds(run_dir, model_col, seed=seed)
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
    return frames, model_col


def _country_rows(summary: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    work = summary[summary["model"].isin(models)].copy()
    if "horizon" in work.columns:
        work = work[work["horizon"].astype(str).isin(["eos", "nan", ""]) | work["horizon"].isna()]
    return work


def run(args: argparse.Namespace) -> None:
    paths = [
        p
        for p in discover_summary_tables(args.output_root, version=args.version)
        if f"_{args.horizon}_v{args.version}" in p.parent.name
    ]
    if not paths:
        raise SystemExit(f"No {args.horizon} v{args.version} summaries under {args.output_root}")
    summary = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    flags = None if args.no_qc else filter_samples_from_target()
    data_dir = Path(args.data_dir)
    rng = np.random.default_rng(args.seed)

    country_records: list[dict] = []
    crop_nulls: dict[tuple[str, str], np.ndarray] = {}
    crop_observed: dict[tuple[str, str], float] = {}

    for crop, models in TABLE1_MODELS.items():
        if args.crops and crop not in args.crops:
            continue
        for model in models:
            rows = _country_rows(summary[summary["crop"] == crop], [model])
            observed_countries: list[float] = []
            null_countries: list[np.ndarray] = []
            print(f"[RUN] {crop} {model}: {len(rows)} countries", flush=True)
            n_done = 0
            t_model = time.perf_counter()
            for row in rows.itertuples(index=False):
                run_dir = Path(str(row.run_dir))
                if str(row.country) not in PAPER_COUNTRIES[crop]:
                    continue
                frames, model_col = _load_seed_frames(
                    run_dir, model, crop, str(row.country), data_dir, flags
                )
                if not frames:
                    print(f"[SKIP] {crop} {row.country} {model}: no predictions")
                    continue
                result = permutation_null_temporal_r(
                    frames,
                    KEY_TARGET,
                    model_col,
                    n_perm=args.n_perm,
                    seed=args.seed,
                    rng=rng,
                )
                stored = float(row.r_temporal)
                if not np.isclose(result.observed, stored, rtol=0.0, atol=5e-5, equal_nan=True):
                    raise SystemExit(
                        f"Temporal r mismatch for {crop} {row.country} {model}: "
                        f"recomputed={result.observed:.6f} stored={stored:.6f}"
                    )
                country_records.append(
                    {
                        "crop": crop,
                        "country": row.country,
                        "model": model,
                        "observed": result.observed,
                        "stored_r_temporal": stored,
                        "null_median": result.null_median,
                        "q025": result.quantile(0.025),
                        "q50": result.quantile(0.50),
                        "q975": result.quantile(0.975),
                        "p_value": result.p_value,
                        "n_seeds": result.n_seeds,
                    }
                )
                observed_countries.append(result.observed)
                null_countries.append(result.null)
                n_done += 1
                print(
                    f"  {crop} {row.country} {model}: observed={result.observed:.4f} "
                    f"({n_done} countries, {time.perf_counter() - t_model:.0f}s)",
                    flush=True,
                )
            if not observed_countries:
                continue
            obs = float(np.nanmedian(observed_countries))
            null = np.nanmedian(np.vstack(null_countries), axis=0)
            crop_observed[(crop, model)] = obs
            crop_nulls[(crop, model)] = null
            n_ge = int(np.sum(null >= obs))
            p_value = (1.0 + n_ge) / (args.n_perm + 1.0)
            print(
                f"[DONE] {crop} {DISPLAY.get(model, model)} "
                f"observed={obs:.3f} null_median={np.median(null):.3f} "
                f"p={p_value:.4f}",
                flush=True,
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    country_df = pd.DataFrame(country_records)
    country_df.to_csv(out_dir / "temporal_null_by_country.csv", index=False)

    summary_rows = []
    for (crop, model), obs in crop_observed.items():
        null = crop_nulls[(crop, model)]
        n_ge = int(np.sum(null >= obs))
        summary_rows.append(
            {
                "crop": crop,
                "model": model,
                "display": DISPLAY.get(model, model),
                "observed": obs,
                "null_median": float(np.median(null)),
                "q025": float(np.quantile(null, 0.025)),
                "q50": float(np.quantile(null, 0.50)),
                "q975": float(np.quantile(null, 0.975)),
                "p_value": (1.0 + n_ge) / (args.n_perm + 1.0),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "temporal_null_table1.csv", index=False)

    _plot(summary_df, crop_nulls, out_dir / "temporal_null.png")
    print(summary_df.to_string(index=False))
    print(f"[DONE] wrote {out_dir}")


def _plot(summary_df: pd.DataFrame, crop_nulls: dict, path: Path) -> None:
    crops = [c for c in ("maize", "wheat") if c in set(summary_df["crop"])]
    if not crops:
        return
    n_models = max(int((summary_df["crop"] == c).sum()) for c in crops)
    fig, axes = plt.subplots(
        len(crops),
        n_models,
        figsize=(2.4 * n_models, 2.6 * len(crops)),
        sharey=True,
        squeeze=False,
    )
    for i, crop in enumerate(crops):
        sub = summary_df[summary_df["crop"] == crop]
        for j in range(n_models):
            ax = axes[i, j]
            if j >= len(sub):
                ax.axis("off")
                continue
            row = sub.iloc[j]
            null = crop_nulls[(crop, row["model"])]
            ax.hist(null, bins=40, color="#4c78a8", alpha=0.85)
            ax.axvline(row["observed"], color="#e45756", linewidth=1.5)
            ax.set_title(f"{crop}\n{row['display']}\np={row['p_value']:.3f}", fontsize=9)
            if i == len(crops) - 1:
                ax.set_xlabel("median temporal r")
            if j == 0:
                ax.set_ylabel("null draws")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--version", type=int, default=4)
    parser.add_argument("--horizon", default="eos")
    parser.add_argument("--data-dir", type=Path, default=Path(PATH_DATA_DIR))
    parser.add_argument("--out-dir", type=Path, default=Path("output/temporal_permutation_null"))
    parser.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--crops", nargs="*", default=None)
    parser.add_argument("--no-qc", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
