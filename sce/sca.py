"""
Stepwise Cluster Analysis -- single tree model (port of ``R/SCA.R``).

The ``SCA`` class wraps the output of :func:`sce.training.do_cluster` and
exposes a scikit-learn-style API (``fit`` / ``predict``) while also
providing the convenience helpers from the original R package
(``summary``, ``importance``, ``evaluate``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .prediction import tree_predict
from .training import do_cluster


ArrayLike = Union[pd.DataFrame, np.ndarray]


def _validate_dataframe(data: ArrayLike, name: str) -> pd.DataFrame:
    if isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise ValueError(f"{name} must be a 2D array or DataFrame")
        return pd.DataFrame(data)
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame or 2D numpy array")
    return data


@dataclass
class SCA:
    """Stepwise Cluster Analysis (single-tree) model.

    Attributes
    ----------
    Tree : ndarray, shape (n_nodes, 8)
        Per-node summary matrix (columns: ``NID, xCol, xVal, lfNID, rtNID,
        lfMat, rtMat, wilk_min``).
    Map : ndarray, shape (n_nodes, n_y)
        Leaf-mean prediction for each node (non-leaf rows are zero).
    XName, YName : list of str
        Predictor / predictant column names.
    """

    Tree: np.ndarray = field(default_factory=lambda: np.empty((0, 8)))
    Map: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    XName: List[str] = field(default_factory=list)
    YName: List[str] = field(default_factory=list)
    type: str = "mean"
    totalNodes: int = 0
    leafNodes: int = 0
    cuttingActions: int = 0
    mergingActions: int = 0
    call: Optional[str] = None
    # Stored only when called through SCE (per-tree extras)
    OOB_error: Optional[float] = None
    OOB_sim: Optional[pd.DataFrame] = None
    Sample: Optional[np.ndarray] = None
    Tree_Info: Optional[dict] = None
    Training_data: Optional[pd.DataFrame] = None
    weight: Optional[float] = None

    # ------------------------------------------------------------------
    def fit(
        self,
        training_data: ArrayLike,
        x: Sequence[str],
        y: Sequence[str],
        nmin: int,
        alpha: float = 0.05,
        resolution: int = 1000,
        verbose: bool = False,
    ) -> "SCA":
        """Fit a single SCA tree (mirrors the R ``sca`` function)."""
        if not (0 < alpha < 1):
            raise ValueError("alpha must be a number between 0 and 1")
        training_data = _validate_dataframe(training_data, "training_data")
        if len(training_data) == 0:
            raise ValueError("training_data is empty")
        x = list(x)
        y = list(y)
        missing_x = [c for c in x if c not in training_data.columns]
        if missing_x:
            raise ValueError(
                "The following predictors are not found in training_data: "
                + ", ".join(missing_x)
            )
        missing_y = [c for c in y if c not in training_data.columns]
        if missing_y:
            raise ValueError(
                "The following predictants are not found in training_data: "
                + ", ".join(missing_y)
            )
        if not (np.isscalar(nmin) and nmin > 0):
            raise ValueError("nmin must be a positive number")
        if not (np.isscalar(resolution) and resolution > 0):
            raise ValueError("resolution must be a positive number")
        if training_data[x].isna().any().any() or training_data[y].isna().any().any():
            raise ValueError("training_data contains missing values")

        x_mat = training_data[x].to_numpy(dtype=float)
        y_mat = training_data[y].to_numpy(dtype=float)
        if x_mat.shape[0] < nmin:
            raise ValueError(f"Sample size ({x_mat.shape[0]}) is less than nmin ({nmin})")

        data = {
            "o_sample_data_x": x_mat,
            "o_sample_data_y": y_mat,
            "n_sample_size": x_mat.shape[0],
            "n_sample_x_cols": x_mat.shape[1],
            "n_sample_y_cols": y_mat.shape[1],
            "n_alpha": float(alpha),
            "n_mapvalue": "mean",
            "resolution": int(resolution),
            "nmin": int(nmin),
        }

        result = do_cluster(
            data,
            nmin=int(nmin),
            resolution=int(resolution),
            verbose=verbose,
        )

        self.Tree = result["Tree"]
        self.Map = result["Map"]
        self.XName = x
        self.YName = y
        self.type = result.get("n_mapvalue", "mean")
        self.totalNodes = int(result["totalNodes"])
        self.leafNodes = int(result["leafNodes"])
        self.cuttingActions = int(result["cuttingActions"])
        self.mergingActions = int(result["mergingActions"])
        self.call = (
            f"sca(training_data=..., x={x}, y={y}, nmin={nmin}, "
            f"alpha={alpha}, resolution={resolution})"
        )
        return self

    # ------------------------------------------------------------------
    def predict(self, newdata: ArrayLike) -> pd.DataFrame:
        """Predict ``newdata`` using the fitted tree."""
        return sca_tree_predict(self, newdata)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"<SCA model: totalNodes={self.totalNodes}, "
            f"leafNodes={self.leafNodes}, "
            f"predictors={self.XName}, predictants={self.YName}>"
        )

    def print_model(self) -> None:
        """Mirror the R ``print.sca`` method."""
        lines = [
            "Stepwise Cluster Analysis (SCA) Model",
            "=====================================",
            "",
            "Call:",
            f"  {self.call}",
            "",
            "Model Structure:",
            f"  Total nodes: {self.totalNodes}",
            f"  Leaf nodes: {self.leafNodes}",
            f"  Cutting actions: {self.cuttingActions}",
            f"  Merging actions: {self.mergingActions}",
            f"  Mapping type: {self.type}",
            "",
            "Variables:",
            f"  Predictors: {', '.join(self.XName)}",
            f"  Predictants: {', '.join(self.YName)}",
        ]
        print("\n".join(lines))

    def summary(self) -> None:
        """Mirror the R ``summary.sca`` method."""
        lines = [
            "Stepwise Cluster Analysis (SCA) Model Summary",
            "============================================",
            "",
            "Model Information:",
            f"  Total nodes: {self.totalNodes}",
            f"  Leaf nodes: {self.leafNodes}",
            f"  Internal nodes: {self.totalNodes - self.leafNodes}",
            f"  Cutting actions: {self.cuttingActions}",
            f"  Merging actions: {self.mergingActions}",
            f"  Mapping type: {self.type}",
            "",
            "Variables:",
            f"  Number of predictors: {len(self.XName)}",
            f"  Number of predictants: {len(self.YName)}",
            f"  Predictors: {', '.join(self.XName)}",
            f"  Predictants: {', '.join(self.YName)}",
        ]
        if self.totalNodes > 0:
            est_depth = int(np.ceil(np.log2(self.totalNodes)))
            internal = max(1, self.totalNodes - self.leafNodes)
            branching = round(self.totalNodes / internal, 2)
            lines += [
                "",
                "Tree Characteristics:",
                f"  Estimated maximum depth: {est_depth}",
                f"  Average branching factor: {branching}",
            ]
        print("\n".join(lines))


# ---------------------------------------------------------------------------
# Functional API mirroring the R interface
# ---------------------------------------------------------------------------
def sca(
    training_data: ArrayLike,
    x: Sequence[str],
    y: Sequence[str],
    nmin: int,
    alpha: float = 0.05,
    resolution: int = 1000,
    verbose: bool = False,
) -> SCA:
    """Functional helper that fits and returns a new :class:`SCA` model."""
    return SCA().fit(
        training_data=training_data,
        x=x,
        y=y,
        nmin=nmin,
        alpha=alpha,
        resolution=resolution,
        verbose=verbose,
    )


def sca_tree_predict(model: SCA, testing_data: ArrayLike) -> pd.DataFrame:
    """Predict ``testing_data`` with the given SCA tree model.

    Returns a :class:`pandas.DataFrame` whose columns are ``model.YName`` and
    whose index is preserved from ``testing_data`` when it is a DataFrame.
    """
    if model is None:
        raise ValueError("model must be an SCA object")
    if testing_data is None:
        raise ValueError("testing_data must be a data frame or matrix")

    if isinstance(testing_data, np.ndarray):
        if testing_data.ndim != 2:
            raise ValueError("testing_data must be a 2D array or DataFrame")
        # Assume the columns are in the order of model.XName
        if testing_data.shape[1] != len(model.XName):
            raise ValueError(
                "When testing_data is a numpy array its columns must match model.XName"
            )
        test_df = pd.DataFrame(testing_data, columns=model.XName)
    else:
        test_df = _validate_dataframe(testing_data, "testing_data")

    if len(test_df) == 0:
        raise ValueError("testing_data is empty")

    missing = [c for c in model.XName if c not in test_df.columns]
    if missing:
        raise ValueError(
            "The following predictors are not found in testing_data: "
            + ", ".join(missing)
        )

    sub = test_df[model.XName].dropna()
    x_mat = sub.to_numpy(dtype=float)
    preds = tree_predict(model.Tree, model.Map, x_mat)
    return pd.DataFrame(preds, columns=list(model.YName), index=sub.index)
