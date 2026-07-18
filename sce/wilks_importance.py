"""
Wilks feature importance (port of ``R/Wilks_importance.R``).

Two helpers are exposed:

* :func:`sca_importance` -- importance scores from a single SCA tree.
* :func:`wilks_importance` -- importance scores from an SCE ensemble,
  optionally weighted by the per-tree OOB R-squared (the default in the
  R package).
"""

from __future__ import annotations

from typing import List, Union

import numpy as np
import pandas as pd


def _trees_from_model(model):
    from .sce import SCE
    from .sca import SCA

    if isinstance(model, SCE):
        return model.trees
    if isinstance(model, SCA):
        return [model]
    if isinstance(model, list):
        return model
    raise TypeError("model must be an SCE / SCA object or a list of fitted trees")


def _tree_importance_dataframe(tree) -> pd.DataFrame:
    """Build a per-node importance dataframe for one tree."""
    df = pd.DataFrame(
        tree.Tree,
        columns=["NID", "xCol", "xVal", "lfNID", "rtNID", "lfMat", "rtMat", "wilk_min"],
    )
    df.loc[df["wilk_min"] <= 0, "wilk_min"] = 0.0
    root_size = float(df.loc[0, "lfMat"] + df.loc[0, "rtMat"])
    if root_size == 0:
        df["Imp"] = 0.0
    else:
        df["Imp"] = ((df["lfMat"] + df["rtMat"]) / root_size) * (1 - df["wilk_min"])
    return df


def sca_importance(model, digits: int = 2) -> pd.DataFrame:
    """Variable importance for a single SCA tree.

    Returns a DataFrame with columns ``Predictor`` and ``Relative_Importance``.
    """
    from .sca import SCA

    if isinstance(model, SCA):
        model_obj = model
    elif hasattr(model, "Tree") and hasattr(model, "XName"):
        model_obj = model
    else:
        raise TypeError("model must be a SCA object or compatible tree model")

    tree_df = _tree_importance_dataframe(model_obj)
    grouped = tree_df.groupby("xCol", sort=True, as_index=False).agg({
        "Imp": "sum",
        "lfMat": "sum",
        "rtMat": "sum",
    })
    # The root row (xCol == 0) is dropped, matching the R code.
    grouped = grouped[grouped["xCol"] > 0].copy()
    if len(grouped) == 0:
        return pd.DataFrame(columns=["Predictor", "Relative_Importance"])

    feature_indices = grouped["xCol"].astype(int).to_numpy() - 1
    predictor_names = [model_obj.XName[i] for i in feature_indices]
    raw_imp = grouped["Imp"].to_numpy(dtype=float)
    total = float(raw_imp.sum())
    rel = raw_imp / total if total > 0 else np.zeros_like(raw_imp)
    return pd.DataFrame(
        {
            "Predictor": predictor_names,
            "Relative_Importance": np.round(rel, decimals=digits),
        }
    )


def wilks_importance(model, oob_weight: bool = True, digits: int = 2) -> pd.DataFrame:
    """Variable importance for an SCE ensemble.

    Parameters
    ----------
    oob_weight : bool, default True
        Weight each tree's importance by its OOB weight. When ``False``,
        importance is aggregated across trees with the median (matching
        the R implementation).
    """
    trees = _trees_from_model(model)

    per_tree_importance: List[pd.DataFrame] = []
    for tree in trees:
        tree_df = _tree_importance_dataframe(tree)
        # Aggregate by predictor column index for this tree.
        agg = tree_df.groupby("xCol", sort=True, as_index=False).agg({
            "Imp": "sum",
        })
        agg = agg[agg["xCol"] > 0]
        if agg.empty:
            continue
        # Map column indices to predictor names (within the tree)
        feature_indices = agg["xCol"].astype(int).to_numpy() - 1
        predictor_names = [tree.XName[i] for i in feature_indices]
        agg = agg.assign(
            Predictor=predictor_names,
            Importance=agg["Imp"].to_numpy(dtype=float),
        )
        if oob_weight:
            agg["Importance"] = agg["Importance"] * float(tree.weight or 0.0)
        per_tree_importance.append(agg[["Predictor", "Importance"]])

    if not per_tree_importance:
        return pd.DataFrame(columns=["Predictor", "Relative_Importance"])

    combined = pd.concat(per_tree_importance, ignore_index=True)

    if oob_weight:
        aggregated = combined.groupby("Predictor", as_index=False)["Importance"].sum()
        aggregated["Importance"] = aggregated["Importance"] / len(trees)
    else:
        aggregated = combined.groupby("Predictor", as_index=False)["Importance"].median()
        aggregated["Importance"] = aggregated["Importance"] / len(trees)

    total = float(aggregated["Importance"].sum())
    if total > 0:
        aggregated["Importance"] = aggregated["Importance"] / total

    return (
        aggregated.rename(columns={"Importance": "Relative_Importance"})
        .assign(Relative_Importance=lambda d: np.round(d["Relative_Importance"], digits))
        .reset_index(drop=True)
    )
