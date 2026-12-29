# CY-Bench modeling

Modeling and evaluation package for CY-Bench, the subnational crop-yield forecasting benchmark.

The published yield and predictor tables live on Zenodo ([concept DOI 10.5281/zenodo.11502142](https://doi.org/10.5281/zenodo.11502142)). Dataset construction and data cards stay in [WUR-AI/AgML-CY-Bench](https://github.com/WUR-AI/AgML-CY-Bench). The KDD paper snapshot of the earlier modeling tree is tagged [`kdd-paper`](https://github.com/WUR-AI/AgML-CY-Bench-Modeling/releases/tag/kdd-paper). Published paper results are on the [dashboard](https://wur-ai.github.io/AgML-CY-Bench-dashboard/).

This repository contains the dataset loaders, implemented models, Hydra configs, and the screening / walk-forward runner.

## Models

- Statistical baselines: average yield, trend
- Feature-engineered ML: ridge, random forest, XGBoost, LightGBM
- Tabular foundation models: TabPFN, TabICL, TabDPT
- Deep sequence models: LSTM, CNN, Transformer, and related late-fusion architectures

Pick a model with `model=<name>`. Implementations are in `cybench/models/`; configs are in `cybench/conf/model/`.

## Setup

```bash
poetry install
poetry run python data_preparation/fetch_zenodo_data.py
```

The fetch script downloads the latest Zenodo release and unpacks it into `cybench/data/`.

## Run one experiment

```bash
poetry run python cybench/runs/run_experiments.py \
  dataset/crop=maize dataset.country=NL model=ridge \
  dataset/temporal=feature_design validation=single \
  experiment.device=cpu experiment.n_repetitions=1
```

Screening and walk-forward use the same entry point. Walk-forward reuses the frozen screening artifacts, so `validation.frozen_screening_dir` must point at the screening split folder that contains `optimal_model.yaml`:

```bash
poetry run python cybench/runs/run_experiments.py \
  dataset/crop=maize dataset.country=NL model=ridge \
  dataset/temporal=feature_design validation=screening \
  experiment.device=cpu experiment.n_repetitions=1

# Hydra writes that folder under the screening run, for example:
# ../output/baselines/maize_NL_ridge_screening_eos_<timestamp>/2016_2017_2018_2019_2020/

poetry run python cybench/runs/run_experiments.py \
  dataset/crop=maize dataset.country=NL model=ridge \
  dataset/temporal=feature_design validation=walk_forward \
  validation.frozen_screening_dir=../output/baselines/<screening_run>/2016_2017_2018_2019_2020 \
  experiment.device=cpu experiment.n_repetitions=1
```

The runner scores each forecast year separately, so temporal and anomaly skill are undefined on a single-year split. After walk-forward finishes, pool the years:

```bash
poetry run python cybench/runs/score_walk_forward.py \
  ../output/baselines/<walk_forward_run>
```

Reported scores cover overall, spatial, temporal, and anomaly skill.
The scorer checks the planned year–seed pairs for new runs and the year
directories and seeds present in older runs. Pass `--allow-partial` to score
available predictions when a run is incomplete.

## Citation

If you use the underlying yield or predictor data, cite the [CY-Bench dataset paper](https://essd.copernicus.org/articles/18/3997/2026/).

If you use the modeling benchmark results from the KDD study, cite:

Kallenberg, M., Janz, P., Jörges, C., Saxena, V., Poudel, P., Rafi, M. M., & Athanasiadis, I. N. (2026). *Benchmarking the State of AI for Crop Yield Forecasting: A Global Assessment Across Modeling Paradigms*. [arXiv:2611.19330](https://arxiv.org/abs/2611.19330).
