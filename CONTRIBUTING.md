# Contributing to CY-Bench modeling

This repository is the modeling and evaluation package for CY-Bench. Dataset preparation, data cards, and Zenodo releases belong in [WUR-AI/AgML-CY-Bench](https://github.com/WUR-AI/AgML-CY-Bench).

## Ways to contribute

1. Fix bugs in loaders, models, configs, or the experiment runner.
2. Improve documentation and tests.
3. Add a model that implements `BaseModel` (`fit` and `predict`) and a Hydra config under `cybench/conf/model/`.

## Make changes

Clone the repository, create a working branch, and open a pull request. Run the tests before submitting:

```bash
poetry install
poetry run pytest
```

A local smoke run:

```bash
poetry run python data_preparation/fetch_zenodo_data.py
poetry run python cybench/runs/run_experiments.py \
  dataset/crop=maize dataset.country=NL model=ridge \
  dataset/temporal=feature_design validation=single \
  experiment.device=cpu experiment.n_repetitions=1
```

Walk-forward needs `validation.frozen_screening_dir` pointing at the screening split folder with `optimal_model.yaml`. Pool the yearly predictions with `cybench/runs/score_walk_forward.py` to compute temporal and anomaly scores.

## Join the AgML team

If you have not yet joined the AgML team, please send an email to agml+join@mail.agml.org.
