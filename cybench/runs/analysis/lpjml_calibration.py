#!/usr/bin/env python3
"""Walk-forward recalibrations of rainfed LPJmL.

The published ``lpjml_bc`` benchmark is left unchanged. This scores extra
variants on the same test region-years, with the same rolling training window:
for test year ``t``, coefficients use only years strictly before ``t``.

- bias-only: ``y' = P + α``, with ``α = mean(y) - mean(P)``
- affine: ``y' = α + β P``, with ``α, β`` from OLS of observed yield on ``P``
- variance: ``y' = ȳ + (σ_y / σ_P) (P - P̄)``, the published LPJmL map

``P`` is the raw rainfed LPJmL yield. A unit with fewer than
``min_location_years`` training overlaps, or with LPJmL standard deviation
below ``min_std`` (affine and variance), uses one country-level fit on that
same origin.

Example::

    poetry run python cybench/runs/analysis/lpjml_calibration.py \\
        --output-root /lustre/backup/SHARED/AIN/agml/output \\
        --out-dir output/lpjml_calibration
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR, PATH_DATA_DIR
from cybench.datasets.yield_quality import HARVEST_YEAR, apply_yield_quality_filter
from cybench.evaluation.aggregated_metrics import compute_report_metrics
from cybench.models.lpjml_model import load_lpjml_yields
from cybench.runs.analysis.benchmark_run_catalog import flatten_report_metrics
from cybench.util.benchmark_scope import is_benchmark_evaluation_crop_country

RAW_COL = "lpjml_raw"
METRIC_FIELDS = ("nrmse", "r2", "r_spatial", "r_temporal", "r_res")


def fit_bias_only(y: np.ndarray, p: np.ndarray) -> tuple[float, float] | None:
    """Mean shift ``α = ȳ - P̄``, slope fixed at 1."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.size < 1 or not np.isfinite(y).all() or not np.isfinite(p).all():
        return None
    alpha = float(y.mean() - p.mean())
    if not np.isfinite(alpha):
        return None
    return alpha, 1.0


def fit_affine(y: np.ndarray, p: np.ndarray, *, min_std: float) -> tuple[float, float] | None:
    """OLS ``y = α + β P`` on the training rows. ``β = Cov(P, y) / Var(P)``."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.size < 2:
        return None
    std_p = float(p.std(ddof=0))
    if not np.isfinite(std_p) or std_p < min_std:
        return None
    var_p = float(np.mean((p - p.mean()) ** 2))
    cov = float(np.mean((p - p.mean()) * (y - y.mean())))
    beta = cov / var_p
    alpha = float(y.mean() - beta * p.mean())
    if not np.isfinite(alpha) or not np.isfinite(beta):
        return None
    return alpha, beta


def fit_variance_match(y: np.ndarray, p: np.ndarray) -> tuple[float, float] | None:
    """Published map ``ȳ + (σ_y / σ_P) (P - P̄)``. A flat ``P`` predicts ``ȳ``."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.size < 1 or not np.isfinite(y).all() or not np.isfinite(p).all():
        return None
    std_p = float(p.std(ddof=0))
    std_y = float(y.std(ddof=0))
    if not np.isfinite(std_y):
        std_y = 0.0
    if not np.isfinite(std_p) or std_p == 0.0:
        return float(y.mean()), 0.0
    beta = std_y / std_p
    alpha = float(y.mean() - beta * p.mean())
    if not np.isfinite(alpha) or not np.isfinite(beta):
        return None
    return alpha, beta


def apply_calibration(p: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return alpha + beta * np.asarray(p, dtype=float)


def _fit(kind: str, y: np.ndarray, p: np.ndarray, *, min_std: float) -> tuple[float, float] | None:
    if kind == "bias":
        return fit_bias_only(y, p)
    if kind == "affine":
        return fit_affine(y, p, min_std=min_std)
    if kind == "variance":
        std_p = float(np.asarray(p, dtype=float).std(ddof=0)) if len(p) else np.nan
        if min_std > 0 and (not np.isfinite(std_p) or std_p < min_std):
            return None
        return fit_variance_match(y, p)
    raise ValueError(f"Unknown calibration {kind!r}")


def _min_years_met(n: int, *, kind: str, min_location_years: int) -> bool:
    needed = 1 if kind == "bias" else 2
    return n >= needed and n >= min_location_years


CALIBRATION_KINDS = ("bias", "affine", "variance")


def calibrate_test_years(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    kind: str,
    min_location_years: int,
    min_std: float,
) -> pd.DataFrame:
    """Calibrate every row in ``test`` from ``train`` only.

    ``train`` and ``test`` need columns ``adm_id`` and ``lpj``. ``train`` also
    needs ``yield``. The result adds ``prediction``, ``alpha``, ``beta``,
    ``scope`` (``region`` or ``country``), ``mean_obs``, and ``mean_lpj``.
    """
    if kind not in CALIBRATION_KINDS:
        raise ValueError(f"kind must be one of {CALIBRATION_KINDS}, got {kind!r}")

    out = test.copy()
    country_y = train[KEY_TARGET].to_numpy(dtype=float)
    country_p = train["lpj"].to_numpy(dtype=float)
    # Country fallback still runs when local σ_P is below min_std.
    country_coef = _fit(kind, country_y, country_p, min_std=0.0)
    country_mean_obs = float(country_y.mean()) if country_y.size else np.nan
    country_mean_lpj = float(country_p.mean()) if country_p.size else np.nan

    local: dict[str, tuple[float, float, float, float]] = {}
    for loc, group in train.groupby(KEY_LOC, sort=False):
        y = group[KEY_TARGET].to_numpy(dtype=float)
        p = group["lpj"].to_numpy(dtype=float)
        if not _min_years_met(y.size, kind=kind, min_location_years=min_location_years):
            continue
        coef = _fit(kind, y, p, min_std=min_std)
        if coef is None:
            continue
        local[str(loc)] = (coef[0], coef[1], float(y.mean()), float(p.mean()))

    alphas = np.empty(len(out), dtype=float)
    betas = np.empty(len(out), dtype=float)
    scopes: list[str] = []
    mean_obs = np.empty(len(out), dtype=float)
    mean_lpj = np.empty(len(out), dtype=float)
    preds = np.empty(len(out), dtype=float)
    lpj = out["lpj"].to_numpy(dtype=float)
    locs = out[KEY_LOC].astype(str).to_numpy()
    for i, loc in enumerate(locs):
        if loc in local:
            alpha, beta, mu_y, mu_p = local[loc]
            scope = "region"
        elif country_coef is not None:
            alpha, beta = country_coef
            mu_y, mu_p = country_mean_obs, country_mean_lpj
            scope = "country"
        else:
            alpha, beta, mu_y, mu_p = np.nan, np.nan, np.nan, np.nan
            scope = "none"
        alphas[i] = alpha
        betas[i] = beta
        mean_obs[i] = mu_y
        mean_lpj[i] = mu_p
        scopes.append(scope)
        preds[i] = alpha + beta * lpj[i] if scope != "none" else np.nan

    out["alpha"] = alphas
    out["beta"] = betas
    out["scope"] = scopes
    out["mean_obs"] = mean_obs
    out["mean_lpj"] = mean_lpj
    out["prediction"] = preds
    return out


def calibrate_walk_forward(
    history: pd.DataFrame,
    test: pd.DataFrame,
    *,
    kind: str,
    min_location_years: int,
    min_std: float,
) -> pd.DataFrame:
    """Refit on years strictly before each test year, then score that year only."""
    parts: list[pd.DataFrame] = []
    for year, test_year in test.groupby(KEY_YEAR, sort=True):
        train = history.loc[history[KEY_YEAR] < int(year)]
        parts.append(
            calibrate_test_years(
                train,
                test_year,
                kind=kind,
                min_location_years=min_location_years,
                min_std=min_std,
            )
        )
    if not parts:
        return test.iloc[0:0].copy()
    calibrated = pd.concat(parts)
    return calibrated.reindex(test.index)


def score_predictions(df: pd.DataFrame, prediction_col: str) -> dict[str, float]:
    """Paper metrics. Anomaly ``r`` is pooled residual correlation (``r_res``)."""
    scored = df.loc[df[prediction_col].notna() & df[KEY_TARGET].notna()].copy()
    flat = flatten_report_metrics(
        compute_report_metrics(scored, target_col=KEY_TARGET, model_col=prediction_col)
    )
    return {key: float(flat[key]) for key in METRIC_FIELDS}


def load_yield_lpj_pairs(
    crop: str,
    country: str,
    *,
    data_dir: Path,
    min_year: int = 2000,
    max_year: int = 2024,
) -> pd.DataFrame:
    """QC-filtered observed yield joined to rainfed LPJmL inside the benchmark window."""
    path = data_dir / crop / country / f"yield_{crop}_{country}.csv"
    raw = pd.read_csv(path)
    filtered, _n_removed = apply_yield_quality_filter(raw, crop, country, data_dir=data_dir)
    year_col = KEY_YEAR if KEY_YEAR in filtered.columns else HARVEST_YEAR
    keep = filtered.loc[:, [KEY_LOC, year_col, KEY_TARGET]].rename(columns={year_col: KEY_YEAR})
    keep[KEY_YEAR] = keep[KEY_YEAR].astype(int)
    keep = keep.loc[keep[KEY_YEAR].between(min_year, max_year)]
    keep = keep.loc[keep[KEY_TARGET].notna() & keep[KEY_TARGET].gt(0)]
    lpj = load_lpjml_yields(crop, country, data_dir=data_dir, variant="rainfed")
    keys = list(zip(keep[KEY_LOC], keep[KEY_YEAR], strict=True))
    keep["lpj"] = [lpj.get(key, np.nan) for key in keys]
    keep = keep.loc[keep["lpj"].notna()].drop_duplicates([KEY_LOC, KEY_YEAR])
    return keep.reset_index(drop=True)


def load_test_rows(preds_dir: Path, crop: str, country: str) -> pd.DataFrame:
    files = sorted(preds_dir.glob(f"{crop}_{country}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No collected predictions in {preds_dir} for {crop}_{country}")
    pred = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    pred = pred.drop_duplicates([KEY_LOC, KEY_YEAR])
    return pred


def discover_eos_collect_dirs(output_root: Path, version: int) -> list[Path]:
    dirs = []
    for path in sorted(output_root.glob(f"paper_walk_forward_*_v{version}")):
        if "pre_qc" in path.name or not path.name.endswith(f"_eos_v{version}"):
            continue
        summary = path / "walk_forward_summary.csv"
        if summary.is_file():
            dirs.append(path)
    return dirs


def iter_lpjml_cases(output_root: Path, version: int) -> list[tuple[str, str, Path]]:
    cases: list[tuple[str, str, Path]] = []
    for collect_dir in discover_eos_collect_dirs(output_root, version):
        summary = pd.read_csv(collect_dir / "walk_forward_summary.csv")
        lpj = summary.loc[summary["model"] == "lpjml_bc"]
        preds_dir = collect_dir / "preds" / "lpjml_bc_eos"
        for rec in lpj.itertuples(index=False):
            crop, country = str(rec.crop), str(rec.country)
            if not is_benchmark_evaluation_crop_country(crop, country):
                continue
            cases.append((crop, country, preds_dir))
    return cases


def evaluate_country(
    crop: str,
    country: str,
    preds_dir: Path,
    *,
    data_dir: Path,
    min_location_years: int,
    min_std: float,
) -> tuple[dict[str, float | str | int], pd.DataFrame]:
    test = load_test_rows(preds_dir, crop, country)
    lpj = load_lpjml_yields(crop, country, data_dir=data_dir, variant="rainfed")
    keys = list(zip(test[KEY_LOC], test[KEY_YEAR].astype(int), strict=True))
    test = test.copy()
    test["lpj"] = [lpj.get(key, np.nan) for key in keys]
    test = test.loc[test["lpj"].notna() & test[KEY_TARGET].notna()].copy()
    test[KEY_YEAR] = test[KEY_YEAR].astype(int)
    first_test_year = int(test[KEY_YEAR].min())
    history = load_yield_lpj_pairs(crop, country, data_dir=data_dir)

    test[RAW_COL] = test["lpj"]
    calibrated: dict[str, pd.DataFrame] = {}
    for kind in CALIBRATION_KINDS:
        calibrated[kind] = calibrate_walk_forward(
            history,
            test[[KEY_LOC, KEY_YEAR, KEY_TARGET, "lpj"]],
            kind=kind,
            min_location_years=min_location_years,
            min_std=min_std,
        )
        test[f"pred_{kind}"] = calibrated[kind]["prediction"].to_numpy()

    row: dict[str, float | str | int] = {
        "crop": crop,
        "country": country,
        "first_test_year": first_test_year,
        "n_test_years": int(test[KEY_YEAR].nunique()),
        "n_samples": int(len(test)),
        "n_history_rows": int(len(history)),
    }
    for kind in CALIBRATION_KINDS:
        scope = calibrated[kind]["scope"]
        row[f"n_{kind}_region"] = int((scope == "region").sum())
        row[f"n_{kind}_country"] = int((scope == "country").sum())
        local = calibrated[kind].loc[scope == "region"]
        row[f"median_beta_{kind}"] = float(local["beta"].median()) if len(local) else np.nan
        row[f"median_alpha_{kind}"] = float(local["alpha"].median()) if len(local) else np.nan

    frames = {
        "raw": test.assign(prediction=test[RAW_COL]),
        "variance": test.assign(prediction=test["pred_variance"]),
        "bias": test.assign(prediction=test["pred_bias"]),
        "affine": test.assign(prediction=test["pred_affine"]),
    }
    for variant, frame in frames.items():
        metrics = score_predictions(frame, "prediction")
        for key, value in metrics.items():
            row[f"{key}_{variant}"] = value

    points = test[[KEY_LOC, KEY_YEAR, KEY_TARGET, "lpj"]].copy()
    points.insert(0, "country", country)
    points.insert(0, "crop", crop)
    affine = calibrated["affine"]
    points["pred_bias"] = test["pred_bias"].to_numpy()
    points["pred_affine"] = test["pred_affine"].to_numpy()
    points["alpha_affine"] = affine["alpha"].to_numpy()
    points["beta_affine"] = affine["beta"].to_numpy()
    points["scope_affine"] = affine["scope"].to_numpy()
    points["mean_obs"] = affine["mean_obs"].to_numpy()
    points["mean_lpj"] = affine["mean_lpj"].to_numpy()
    return row, points


def median_iqr(series: pd.Series) -> str:
    return (
        f"{series.median():.3f} "
        f"[{series.quantile(0.25):.3f}, {series.quantile(0.75):.3f}]"
    )


def summary_table(country_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = {
        "raw": "Uncalibrated LPJmL",
        "variance": "Mean/variance matching",
        "bias": "Bias-only",
        "affine": "Affine",
    }
    for crop, group in country_metrics.groupby("crop"):
        for variant, label in labels.items():
            rec: dict[str, str | int] = {
                "crop": str(crop),
                "variant": label,
                "n_countries": int(len(group)),
            }
            for metric in METRIC_FIELDS:
                rec[metric] = median_iqr(group[f"{metric}_{variant}"])
            rows.append(rec)
    return pd.DataFrame(rows)


def plot_diagnostic(points: pd.DataFrame, path: Path) -> None:
    """Test-year yield against rainfed LPJmL, and the training-period slope."""
    crops = [crop for crop in ("maize", "wheat") if crop in set(points["crop"])]
    fig, axes = plt.subplots(2, len(crops), figsize=(5.2 * len(crops), 8.2), squeeze=False)
    for col, crop in enumerate(crops):
        crop_pts = points.loc[points["crop"] == crop]
        _plot_levels(axes[0, col], crop_pts, crop)
        _plot_anomalies(axes[1, col], crop_pts, crop)
    fig.suptitle(
        "Rainfed LPJmL on walk-forward test years\n"
        "Each test year is calibrated only on earlier years",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_levels(ax: plt.Axes, crop_pts: pd.DataFrame, crop: str) -> None:
    x = crop_pts["lpj"].to_numpy(dtype=float)
    y = crop_pts[KEY_TARGET].to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    ax.hexbin(
        x,
        y,
        gridsize=50,
        cmap="Blues",
        mincnt=1,
        bins="log",
        linewidths=0,
    )
    limit = float(np.nanpercentile(np.concatenate([x, y]), 99))
    limit = max(limit, 1.0)
    ax.plot([0, limit], [0, limit], color="#333333", linestyle="--", linewidth=1, label="1:1")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{crop.capitalize()}: observed vs LPJmL")
    ax.set_xlabel("LPJmL rainfed yield (t/ha)")
    ax.set_ylabel("Observed yield (t/ha)")
    ax.legend(frameon=False, loc="upper left")


def _plot_anomalies(ax: plt.Axes, crop_pts: pd.DataFrame, crop: str) -> None:
    local = crop_pts.loc[crop_pts["scope_affine"] == "region"].copy()
    x = (local["lpj"] - local["mean_lpj"]).to_numpy(dtype=float)
    y = (local[KEY_TARGET] - local["mean_obs"]).to_numpy(dtype=float)
    beta = local["beta_affine"].to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(beta)
    if not finite.any():
        ax.set_axis_off()
        return
    local = local.iloc[np.flatnonzero(finite)]
    x, y = x[finite], y[finite]
    # One slope per region, not per test row.
    region_beta = local.groupby(["country", KEY_LOC], sort=False)["beta_affine"].median()
    ax.scatter(x, y, s=6, c="#4c78a8", alpha=0.15, linewidths=0, rasterized=True)
    span = float(np.nanpercentile(np.abs(np.concatenate([x, y])), 99))
    span = max(span, 0.5)
    grid = np.linspace(-span, span, 50)
    ax.plot(grid, grid, color="#333333", linestyle="--", linewidth=1.2, label="Bias-only (slope 1)")
    median_beta = float(region_beta.median())
    q25, q75 = (float(region_beta.quantile(0.25)), float(region_beta.quantile(0.75)))
    ax.fill_between(
        grid,
        q25 * grid,
        q75 * grid,
        color="#e45756",
        alpha=0.18,
        linewidth=0,
        label=f"Affine slope IQR [{q25:.2f}, {q75:.2f}]",
    )
    ax.plot(
        grid,
        median_beta * grid,
        color="#e45756",
        linewidth=1.6,
        label=f"Median affine slope {median_beta:.2f}",
    )
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{crop.capitalize()}: training-mean anomalies")
    ax.set_xlabel("LPJmL − region training mean (t/ha)")
    ax.set_ylabel("Observed − region training mean (t/ha)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.axhline(0, color="#bbbbbb", linewidth=0.6)
    ax.axvline(0, color="#bbbbbb", linewidth=0.6)


def run(args: argparse.Namespace) -> pd.DataFrame:
    output_root = Path(args.output_root)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    point_frames = []
    for crop, country, preds_dir in iter_lpjml_cases(output_root, args.version):
        row, points = evaluate_country(
            crop,
            country,
            preds_dir,
            data_dir=data_dir,
            min_location_years=args.min_location_years,
            min_std=args.min_std,
        )
        rows.append(row)
        point_frames.append(points)
        print(
            f"{crop} {country}: NRMSE raw {row['nrmse_raw']:.3f} "
            f"variance {row['nrmse_variance']:.3f} "
            f"bias {row['nrmse_bias']:.3f} affine {row['nrmse_affine']:.3f}",
            flush=True,
        )
    country_metrics = pd.DataFrame(rows)
    country_metrics.to_csv(out_dir / "lpjml_calibration_by_country.csv", index=False)
    summary = summary_table(country_metrics)
    summary.to_csv(out_dir / "lpjml_calibration_summary.csv", index=False)
    points = pd.concat(point_frames, ignore_index=True)
    points.to_csv(out_dir / "lpjml_calibration_test_points.csv", index=False)
    plot_diagnostic(points, out_dir / "lpjml_calibration_diagnostic.png")
    print(summary.to_string(index=False))
    return country_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/lustre/backup/SHARED/AIN/agml/output"),
    )
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=Path(PATH_DATA_DIR))
    parser.add_argument("--out-dir", type=Path, default=Path("output/lpjml_calibration"))
    parser.add_argument("--min-location-years", type=int, default=5)
    parser.add_argument("--min-std", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
