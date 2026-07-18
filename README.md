# SCE: Stepwise Clustered Ensemble (Python)

Python port of the R package [`SCE`](https://doi.org/10.5194/hess-25-4947-2021)
(v1.1.4) by Kailong Li.

The package implements:

* **SCA** -- a single Stepwise Cluster Analysis tree.
* **SCE** -- a bootstrap-aggregated ensemble of SCA trees with
  out-of-bag (OOB) weighting.
* **Wilks feature importance** at both tree and ensemble level.
* **Recursive Feature Elimination (RFE)** built on top of SCE.
* **Goodness-of-fit** metrics: MAE, RMSE, NSE, log-NSE, R^2, KGE.

The Python API mirrors the R interface so existing analyses can be
translated mechanically.

## Installation

This project is managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync                          # create .venv and install the package
uv sync --extra tutorial         # also install matplotlib + pyreadr (for Tutorial/)
```

Classic pip install:

```bash
pip install -e .
pip install -e ".[tutorial]"     # or .[plot,rdata]
```

Hard dependencies: `numpy`, `pandas`, `scipy`, `joblib`.

* `pyreadr` is needed to load the bundled example `.rda` datasets.
* `matplotlib` is optional and only used by `plot_rfe()`.

Split search during tree training uses vectorised NumPy batching: all
candidate split points at a node are evaluated in one pass rather than
one split at a time.

## Quick start

```python
from sce import (
    sca, sce,
    predict, importance, evaluate,
    load_streamflow_training_10var,
    load_streamflow_testing_10var,
)

training = load_streamflow_training_10var()
testing  = load_streamflow_testing_10var()

predictors = ["Prcp", "SRad", "Tmax", "Tmin", "VP",
              "smlt", "swvl1", "swvl2", "swvl3", "swvl4"]
predictants = ["Flow"]

# Single tree
sca_model = sca(training, x=predictors, y=predictants,
                nmin=5, alpha=0.05, resolution=100)
sca_pred  = predict(sca_model, testing)
print(importance(sca_model))

# Ensemble (40 trees)
sce_model = sce(training, x=predictors, y=predictants,
                mfeature=round(0.5 * len(predictors)),
                nmin=5, ntree=40, alpha=0.05, resolution=100,
                random_state=0)
sce_pred  = predict(sce_model, testing)  # dict with Training / Validation / Testing
print(importance(sce_model, oob_weight=True))
print(evaluate(sce_model, testing_data=testing, training_data=training, digits=2))
```

A full walkthrough (mirroring the original `Tutorial.r`) is in
[`Tutorial/tutorial.py`](Tutorial/tutorial.py):

```bash
uv run python Tutorial/tutorial.py
```

## Project layout

```
sce/                 # installable package
  data/              # bundled example .rda datasets
Tutorial/            # tutorial script
pyproject.toml       # package metadata (uv / pip)
```

## API summary

| Topic | Function / class |
|---|---|
| Single tree | `SCA`, `sca()`, `sca_tree_predict()` |
| Ensemble | `SCE`, `sce()` |
| Ensemble prediction helpers | `model_simulation()`, `sce_prediction()`, `training_prediction()`, `oob_validation()` |
| Evaluation | `gof()`, `sca_model_evaluation()`, `sce_model_evaluation()` |
| Importance | `sca_importance()`, `wilks_importance()` |
| RFE | `rfe_sce()`, `plot_rfe()` |
| Generics | `predict()`, `importance()`, `evaluate()`, `summary()` |
| Example data | `load_*` functions in `sce.datasets` |

## Mapping from the R API

| R | Python |
|---|---|
| `sca(training_data=..., x, y, nmin, alpha, resolution)` | `sca(training_data, x, y, nmin, alpha=..., resolution=...)` |
| `sce(training_data=..., x, y, mfeature, nmin, ntree, alpha, resolution, parallel)` | `sce(training_data, x, y, mfeature, nmin, ntree, alpha=..., resolution=..., parallel=True, n_jobs=None, random_state=None)` |
| `predict(model, newdata)` | `predict(model, newdata)` or `model.predict(newdata)` |
| `importance(model)` | `importance(model)` |
| `evaluate(model, testing_data, training_data)` | `evaluate(model, testing_data, training_data)` |
| `model_simulation(model, testing_data)` | `model_simulation(model, testing_data)` -> dict |
| `rfe_sce(...)` | `rfe_sce(...)` -> dict with `summary`, `performances`, `importance_scores` |
| `plot_rfe(result)` | `plot_rfe(result)` (matplotlib) |
| `set.seed(0)` | `random_state=0` argument on `sce()` |
| `parallel=TRUE` (R) | `parallel=True`, `n_jobs=None` on `sce()` |

## Determinism

Random number generation uses `numpy.random.default_rng(random_state)`,
which is independent of R's RNG. The ensemble structure (number of trees,
features per tree, OOB weighting) is identical, but the exact set of
bootstrap samples and selected features will differ from a `set.seed()`
R run. Results across runs of this Python port are reproducible with the
same `random_state`.

## Reference

Li, K., Huang, G., & Baetz, B. (2021). Development of a Wilks feature
importance method with improved variable rankings for supporting
hydrological inference and modelling. *Hydrology and Earth System
Sciences*, 25(9), 4947-4966. <https://doi.org/10.5194/hess-25-4947-2021>

## License

GPL-3.0-or-later, matching the original R package.
