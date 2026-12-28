# Models

All models implement `BaseModel`: `fit` and `predict_batch`. Dataset-backed models can override `predict`.

## Implemented models

- **Average / trend.** Naive average-yield baseline, and linear or quadratic trend models.
- **Ridge / random forest.** scikit-learn baselines on designed features. Hyperparameter search can be enabled through the model `fit` path.
- **XGBoost / LightGBM.** Gradient-boosted trees on the same tabular features.
- **TabPFN / TabICL / TabDPT.** Tabular foundation models.
- **Sequence models.** LSTM, CNN, Transformer, and related late-fusion architectures trained by `TorchTrainer`.

Select a model with the Hydra override `model=<name>`. Configs live in `cybench/conf/model/`.
