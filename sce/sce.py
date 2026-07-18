"""
Stepwise Clustered Ensemble (port of ``R/SCE.R``).

The ensemble draws ``ntree`` bootstrap samples from the training data, fits
an :class:`SCA` tree on a random subset of ``mfeature`` predictors per
sample, and combines the trees with weights derived from out-of-bag (OOB)
R-squared.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .sca import SCA, sca_tree_predict
from .sca import _validate_dataframe

ArrayLike = Union[pd.DataFrame, np.ndarray]


def _process_tree(args):
    """Helper used by both serial and parallel back-ends.

    ``args`` is a tuple of pickle-friendly inputs because :mod:`joblib`
    passes the function and arguments by pickling them when using the
    ``loky`` backend.
    """
    (
        tree_label,
        feature_idx,
        bootstrap_sample,
        x_data,
        y_data,
        x_names,
        y_names,
        nmin,
        alpha,
        resolution,
        verbose,
    ) = args

    feature_names = [x_names[i] for i in feature_idx]
    sample_idx = bootstrap_sample
    train_x = x_data.iloc[sample_idx][feature_names].reset_index(drop=True)
    train_y = y_data.iloc[sample_idx][y_names].reset_index(drop=True)
    tree_data = pd.concat([train_x, train_y], axis=1)

    model = SCA().fit(
        training_data=tree_data,
        x=feature_names,
        y=y_names,
        nmin=int(nmin),
        alpha=float(alpha),
        resolution=int(resolution),
        verbose=verbose,
    )

    n_samples = len(x_data)
    sample_counts = np.bincount(sample_idx, minlength=n_samples)
    oob_indices = np.where(sample_counts == 0)[0]

    oob_x = x_data.iloc[oob_indices][feature_names].reset_index(drop=True)
    oob_y = y_data.iloc[oob_indices][y_names].reset_index(drop=True)

    if len(oob_indices) > 0:
        oob_preds = sca_tree_predict(model, oob_x)
        if oob_y.shape[1] == 1:
            obs = oob_y.iloc[:, 0].to_numpy(dtype=float)
            sim = oob_preds.iloc[:, 0].to_numpy(dtype=float)
            denom = float(np.sum((obs - obs.mean()) ** 2))
            oob_r2 = 1.0 - (float(np.sum((obs - sim) ** 2)) / denom) if denom > 0 else 0.0
        else:
            r2s = []
            for col in range(oob_y.shape[1]):
                obs = oob_y.iloc[:, col].to_numpy(dtype=float)
                sim = oob_preds.iloc[:, col].to_numpy(dtype=float)
                denom = float(np.sum((obs - obs.mean()) ** 2))
                r2s.append(
                    1.0 - (float(np.sum((obs - sim) ** 2)) / denom) if denom > 0 else 0.0
                )
            oob_r2 = float(np.mean(r2s))
    else:
        oob_preds = pd.DataFrame(columns=y_names)
        oob_r2 = 0.0

    model.OOB_error = float(oob_r2)
    model.OOB_sim = oob_preds
    model.Sample = sample_idx
    model.Tree_Info = {
        "Tree": tree_label,
        "Features": feature_names,
        "Sample_Indices": sample_idx,
        "OOB_Indices": oob_indices,
        "OOB_XData": oob_x,
        "OOB_YData": oob_y,
    }
    model.Training_data = tree_data
    return model


@dataclass
class SCE:
    """Stepwise Clustered Ensemble.

    Attributes
    ----------
    trees : list of SCA
        The fitted SCA trees with their attached OOB diagnostics and
        weights.
    predictors, predictants : list of str
    parameters : dict
        Hyper-parameters used to fit the model.
    """

    trees: List[SCA] = field(default_factory=list)
    predictors: List[str] = field(default_factory=list)
    predictants: List[str] = field(default_factory=list)
    parameters: dict = field(default_factory=dict)
    call: Optional[str] = None

    # ------------------------------------------------------------------
    def fit(
        self,
        training_data: ArrayLike,
        x: Sequence[str],
        y: Sequence[str],
        mfeature: int,
        nmin: int,
        ntree: int,
        alpha: float = 0.05,
        resolution: int = 1000,
        verbose: bool = False,
        parallel: bool = True,
        n_jobs: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> "SCE":
        """Train the ensemble."""
        if not (0 < alpha < 1):
            raise ValueError("alpha must be a number between 0 and 1")
        if not (np.isscalar(nmin) and nmin > 0):
            raise ValueError("nmin must be a positive number")
        if not (np.isscalar(ntree) and ntree > 0):
            raise ValueError("ntree must be a positive number")
        x = list(x)
        y = list(y)
        if not (np.isscalar(mfeature) and 0 < mfeature <= len(x)):
            raise ValueError(
                f"mfeature must be between 1 and number of predictors ({len(x)})"
            )
        if not (np.isscalar(resolution) and resolution > 0):
            raise ValueError("resolution must be a positive number")

        training_data = _validate_dataframe(training_data, "training_data")
        if len(training_data) == 0:
            raise ValueError("training_data is empty")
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
        if training_data[x].isna().any().any() or training_data[y].isna().any().any():
            raise ValueError("training_data contains missing values")

        x_data = training_data[x].astype(float).reset_index(drop=True)
        y_data = training_data[y].astype(float).reset_index(drop=True)
        if len(x_data) < nmin:
            raise ValueError(
                f"Sample size ({len(x_data)}) is less than nmin ({nmin})"
            )

        n_samples = len(x_data)
        n_predictors = len(x)

        rng = np.random.default_rng(random_state)
        random_features = [
            np.sort(rng.choice(n_predictors, size=int(mfeature), replace=False))
            for _ in range(int(ntree))
        ]
        bootstrap_samples = [
            rng.integers(low=0, high=n_samples, size=n_samples)
            for _ in range(int(ntree))
        ]

        task_args = [
            (
                f"SCA_{i + 1}",
                random_features[i],
                bootstrap_samples[i],
                x_data,
                y_data,
                x,
                y,
                int(nmin),
                float(alpha),
                int(resolution),
                verbose,
            )
            for i in range(int(ntree))
        ]

        use_parallel = bool(parallel)
        if use_parallel:
            try:
                cpu_total = os.cpu_count() or 1
            except NotImplementedError:
                cpu_total = 1
            if cpu_total < 2:
                use_parallel = False

        if use_parallel:
            try:
                from joblib import Parallel, delayed
            except ImportError:
                use_parallel = False

        if use_parallel:
            max_jobs = min(os.cpu_count() or 1, int(ntree))
            workers = int(n_jobs) if n_jobs is not None else max_jobs
            workers = max(1, min(workers, max_jobs))
            trees = Parallel(n_jobs=workers)(delayed(_process_tree)(a) for a in task_args)
        else:
            trees = [_process_tree(a) for a in task_args]

        # ------------------------------------------------------------
        # Weight calculation based on OOB R-squared (mirrors R version).
        # ------------------------------------------------------------
        oob_r2 = np.array(
            [t.OOB_error if t.OOB_error is not None and not np.isnan(t.OOB_error) else 0.0
             for t in trees],
            dtype=float,
        )
        oob_r2[oob_r2 < 0] = 0.0
        weights = np.zeros_like(oob_r2)
        non_zero = np.where(oob_r2 > 0)[0]

        if non_zero.size > 0:
            oob_r2[oob_r2 == 1] = 0.999999
            log_odds = np.log10(oob_r2[non_zero] / (1.0 - oob_r2[non_zero]))
            if non_zero.size == 1:
                weights[non_zero] = 1.0
            elif np.ptp(log_odds) == 0:
                weights[non_zero] = 1.0 / non_zero.size
            else:
                rng_lo = log_odds.max() - log_odds.min()
                if rng_lo == 0:
                    weights[non_zero] = 1.0 / non_zero.size
                else:
                    scaled = (log_odds - log_odds.min()) / rng_lo
                    s = scaled.sum()
                    weights[non_zero] = scaled / s if s > 0 else 1.0 / non_zero.size
        else:
            weights[:] = 1.0 / len(oob_r2)

        for tree, w in zip(trees, weights):
            tree.weight = float(w)

        self.trees = trees
        self.predictors = x
        self.predictants = y
        self.parameters = {
            "n_trees": int(ntree),
            "mfeature": int(mfeature),
            "nmin": int(nmin),
            "alpha": float(alpha),
            "resolution": int(resolution),
            "n_samples": n_samples,
            "n_predictors": len(x),
            "n_predictants": len(y),
        }
        self.call = (
            f"sce(training_data=..., x={x}, y={y}, mfeature={mfeature}, "
            f"nmin={nmin}, ntree={ntree}, alpha={alpha}, resolution={resolution})"
        )
        return self

    # ------------------------------------------------------------------
    def predict(self, newdata: ArrayLike):
        """Return a dict with ``Training``, ``Validation`` and ``Testing`` dataframes."""
        # Local import to avoid a circular dependency at module load time.
        from .model_simulation import model_simulation

        return model_simulation(self, newdata)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"<SCE model: n_trees={self.parameters.get('n_trees', len(self.trees))}, "
            f"predictors={self.predictors}, predictants={self.predictants}>"
        )

    # ------------------------------------------------------------------
    def print_model(self) -> None:
        """Mirror the R ``print.sce`` method."""
        oob = np.array([t.OOB_error or 0.0 for t in self.trees], dtype=float)
        lines = [
            "Stepwise Clustered Ensemble (SCE) Model",
            "=======================================",
            "",
            "Call:",
            f"  {self.call}",
            "",
            "Model Parameters:",
            f"  Number of trees: {self.parameters.get('n_trees')}",
            f"  Features per tree: {self.parameters.get('mfeature')}",
            f"  Minimum samples per node: {self.parameters.get('nmin')}",
            f"  Alpha (significance level): {self.parameters.get('alpha')}",
            f"  Resolution: {self.parameters.get('resolution')}",
            f"  Training samples: {self.parameters.get('n_samples')}",
            f"  Predictors: {self.parameters.get('n_predictors')}",
            f"  Predictants: {self.parameters.get('n_predictants')}",
            "",
            f"Predictors: {', '.join(self.predictors)}",
            f"Predictants: {', '.join(self.predictants)}",
            "",
            "Model Performance:",
            f"  Average OOB R-squared: {round(float(oob.mean()), 4)}",
            f"  Min OOB R-squared: {round(float(oob.min()), 4)}",
            f"  Max OOB R-squared: {round(float(oob.max()), 4)}",
        ]
        print("\n".join(lines))

    def summary(self) -> None:
        """Mirror the R ``summary.sce`` method."""
        oob = np.array([t.OOB_error or 0.0 for t in self.trees], dtype=float)
        total_nodes = np.array([t.totalNodes for t in self.trees], dtype=float)
        leaf_nodes = np.array([t.leafNodes for t in self.trees], dtype=float)
        weights = np.array([t.weight or 0.0 for t in self.trees], dtype=float)

        lines = [
            "Stepwise Clustered Ensemble (SCE) Model Summary",
            "==============================================",
            "",
            "Model Information:",
            f"  Number of trees: {self.parameters.get('n_trees')}",
            f"  Features per tree: {self.parameters.get('mfeature')}",
            f"  Training samples: {self.parameters.get('n_samples')}",
            f"  Predictors: {self.parameters.get('n_predictors')}",
            f"  Predictants: {self.parameters.get('n_predictants')}",
            "",
            "Out-of-Bag Performance:",
            f"  Mean R-squared: {round(float(np.mean(oob)), 4)}",
            f"  Median R-squared: {round(float(np.median(oob)), 4)}",
            f"  Standard deviation: {round(float(np.std(oob, ddof=1)) if oob.size > 1 else 0.0, 4)}",
            f"  Min R-squared: {round(float(np.min(oob)), 4)}",
            f"  Max R-squared: {round(float(np.max(oob)), 4)}",
            f"  Trees with R-squared > 0.5: {int(np.sum(oob > 0.5))}",
            f"  Trees with R-squared > 0.7: {int(np.sum(oob > 0.7))}",
            "",
            "Tree Structure:",
            f"  Average total nodes per tree: {round(float(np.mean(total_nodes)), 1)}",
            f"  Average leaf nodes per tree: {round(float(np.mean(leaf_nodes)), 1)}",
            f"  Average tree depth: {round(float(np.mean(np.log2(np.clip(total_nodes, 1, None)))), 1)}",
            "",
            "Tree Weights:",
            f"  Mean weight: {round(float(np.mean(weights)), 4)}",
            f"  Weight range: {(round(float(np.min(weights)), 4), round(float(np.max(weights)), 4))}",
            f"  Weight standard deviation: {round(float(np.std(weights, ddof=1)) if weights.size > 1 else 0.0, 4)}",
        ]
        print("\n".join(lines))


# ---------------------------------------------------------------------------
# Functional API mirroring the R interface
# ---------------------------------------------------------------------------
def sce(
    training_data: ArrayLike,
    x: Sequence[str],
    y: Sequence[str],
    mfeature: int,
    nmin: int,
    ntree: int,
    alpha: float = 0.05,
    resolution: int = 1000,
    verbose: bool = False,
    parallel: bool = True,
    n_jobs: Optional[int] = None,
    random_state: Optional[int] = None,
) -> SCE:
    """Functional helper that fits and returns a new :class:`SCE`."""
    return SCE().fit(
        training_data=training_data,
        x=x,
        y=y,
        mfeature=mfeature,
        nmin=nmin,
        ntree=ntree,
        alpha=alpha,
        resolution=resolution,
        verbose=verbose,
        parallel=parallel,
        n_jobs=n_jobs,
        random_state=random_state,
    )
