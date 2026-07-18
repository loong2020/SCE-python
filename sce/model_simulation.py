"""
Ensemble prediction helpers (port of ``R/Model_simulation.R``).

* :func:`sce_prediction` -- weighted ensemble prediction for new data.
* :func:`training_prediction` -- weighted ensemble prediction over the
  original training sample (each tree predicts only on its bootstrap rows).
* :func:`oob_validation` -- weighted ensemble prediction on the
  out-of-bag rows for each tree.
* :func:`model_simulation` -- convenience wrapper that returns all three.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd

from .sca import sca_tree_predict

ArrayLike = Union[pd.DataFrame, np.ndarray]


def _to_tree_list(model):
    from .sce import SCE
    if isinstance(model, SCE):
        return model.trees
    if isinstance(model, (list, tuple)):
        return list(model)
    raise TypeError("model must be an SCE object or list of fitted SCA trees")


def sce_prediction(model, x_sample: ArrayLike) -> pd.DataFrame:
    """Weighted ensemble prediction on the supplied predictor matrix."""
    if x_sample is None:
        raise ValueError("x_sample must be a data frame or matrix")
    if isinstance(x_sample, np.ndarray):
        if x_sample.ndim != 2:
            raise ValueError("x_sample must be 2D")
        # Convert to DataFrame using the first tree's XName
        trees = _to_tree_list(model)
        x_sample = pd.DataFrame(x_sample, columns=trees[0].XName)
    elif not isinstance(x_sample, pd.DataFrame):
        raise TypeError("x_sample must be a pandas DataFrame or 2D numpy array")
    if len(x_sample) == 0:
        raise ValueError("x_sample is empty")

    trees = _to_tree_list(model)
    predictant_names = trees[0].YName
    num_predictants = len(predictant_names)

    predictions = []
    for t in trees:
        pred = sca_tree_predict(t, x_sample)
        # Re-align the index in case rows were dropped during NA omission.
        pred = pred.reindex(x_sample.index)
        predictions.append(pred * (t.weight or 0.0))

    out = np.zeros((len(x_sample), num_predictants), dtype=float)
    for i, name in enumerate(predictant_names):
        col_stack = np.column_stack([p[name].to_numpy(dtype=float) for p in predictions])
        # ``np.sum`` (not ``nansum``) so that rows containing NaNs in the
        # input testing matrix are propagated as NaN predictions rather
        # than being silently turned into zero.
        out[:, i] = np.sum(col_stack, axis=1)

    return pd.DataFrame(out, columns=predictant_names, index=x_sample.index)


def _n_training_rows(model, trees) -> int:
    """Full training length for aligning Training / Validation simulations."""
    from .sce import SCE

    if isinstance(model, SCE):
        n = model.parameters.get("n_samples")
        if n is not None:
            return int(n)
    maxima = [
        int(np.max(t.Sample))
        for t in trees
        if t.Sample is not None and len(t.Sample) > 0
    ]
    if not maxima:
        raise ValueError("Cannot determine training sample size from model trees")
    return max(maxima) + 1


def training_prediction(model) -> pd.DataFrame:
    """Weighted training-set ensemble prediction.

    Each tree predicts on the rows used to fit it; results are aggregated
    using the tree weights and the bootstrap row IDs. The returned frame has
    one row per original training observation (NaN where never bootstrapped).
    """
    trees = _to_tree_list(model)
    predictant_names = trees[0].YName
    n_samples = _n_training_rows(model, trees)

    records = []
    for t in trees:
        pred = sca_tree_predict(t, t.Training_data)
        pred = pred.reindex(pd.RangeIndex(len(t.Training_data)))
        frame = pred.copy()
        frame.insert(0, "ID", t.Sample)
        frame["weight"] = t.weight or 0.0
        records.append(frame)

    combined = pd.concat(records, ignore_index=True)
    combined.columns = ["ID"] + list(predictant_names) + ["weight"]

    result = pd.DataFrame(index=np.arange(n_samples))
    for name in predictant_names:
        weighted_sum = (combined[name] * combined["weight"]).groupby(combined["ID"]).sum()
        weight_sum = combined.groupby("ID")["weight"].sum()
        result[name] = (weighted_sum / weight_sum).reindex(result.index)

    return result.reset_index(drop=True)


def oob_validation(model) -> pd.DataFrame:
    """Weighted out-of-bag ensemble prediction.

    Returns one row per original training observation (NaN where never OOB).
    """
    trees = _to_tree_list(model)
    predictant_names = trees[0].YName
    n_samples = _n_training_rows(model, trees)

    records = []
    for t in trees:
        if t.Tree_Info is None or t.OOB_sim is None:
            continue
        oob_idx = t.Tree_Info.get("OOB_Indices", np.empty(0, dtype=int))
        if len(oob_idx) == 0:
            continue
        frame = t.OOB_sim.copy().reset_index(drop=True)
        frame.insert(0, "ID", oob_idx)
        frame["weight"] = t.weight or 0.0
        records.append(frame)

    if not records:
        return pd.DataFrame(
            np.nan, index=np.arange(n_samples), columns=list(predictant_names)
        )

    combined = pd.concat(records, ignore_index=True)
    combined.columns = ["ID"] + list(predictant_names) + ["weight"]

    result = pd.DataFrame(index=np.arange(n_samples))
    for name in predictant_names:
        weighted_sum = (combined[name] * combined["weight"]).groupby(combined["ID"]).sum()
        weight_sum = combined.groupby("ID")["weight"].sum()
        result[name] = (weighted_sum / weight_sum).reindex(result.index)
    return result.reset_index(drop=True)


def model_simulation(model, testing_data: ArrayLike) -> dict:
    """Return Training, Validation (OOB), and Testing predictions.

    Mirrors the R ``model_simulation`` helper. The returned object is a
    plain ``dict`` with keys ``Training``, ``Validation`` and ``Testing``.
    """
    if model is None:
        raise ValueError("model must be an SCE object or list")
    if testing_data is None:
        raise ValueError("testing_data must be a data frame or matrix")
    if isinstance(testing_data, np.ndarray):
        if testing_data.ndim != 2:
            raise ValueError("testing_data must be 2D")
        trees = _to_tree_list(model)
        # Assume column order matches the first tree's XName
        testing_data = pd.DataFrame(testing_data, columns=trees[0].XName)
    elif not isinstance(testing_data, pd.DataFrame):
        raise TypeError("testing_data must be a pandas DataFrame or 2D numpy array")
    if len(testing_data) == 0:
        raise ValueError("testing_data is empty")

    training_sim = training_prediction(model)
    validation_sim = oob_validation(model)
    testing_sim = sce_prediction(model, testing_data)
    return {
        "Training": training_sim,
        "Validation": validation_sim,
        "Testing": testing_sim,
    }
