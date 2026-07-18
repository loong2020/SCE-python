"""
Recursive Feature Elimination for SCE (port of ``R/RFE_SCE.R``).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .model_evaluation import sce_model_evaluation
from .model_simulation import model_simulation
from .sce import sce as sce_fit
from .wilks_importance import wilks_importance


def rfe_sce(
    training_data: pd.DataFrame,
    testing_data: pd.DataFrame,
    predictors: Sequence[str],
    predictant: Sequence[str],
    nmin: int,
    ntree: int,
    alpha: float = 0.05,
    resolution: int = 1000,
    step: int = 1,
    verbose: bool = True,
    parallel: bool = True,
    n_jobs: Optional[int] = None,
    random_state: Optional[int] = None,
) -> dict:
    """Recursive feature elimination for the SCE ensemble.

    Returns a dict with ``summary`` (DataFrame), ``performances``
    (list/dict of evaluation tables) and ``importance_scores``
    (list of importance DataFrames).
    """
    if not isinstance(training_data, pd.DataFrame) or not isinstance(testing_data, pd.DataFrame):
        raise TypeError("All data inputs must be pandas DataFrames")
    predictors = list(predictors)
    predictant = list(predictant)
    if len(predictors) < 2:
        raise ValueError("predictors must contain at least 2 elements")
    if len(predictant) == 0:
        raise ValueError("predictant must be a non-empty character vector")
    if step < 1 or step > len(predictors) - len(predictant):
        raise ValueError(
            "step must be a positive integer less than or equal to "
            "the number of predictors minus the number of predictants"
        )

    current_predictors = list(predictors)
    summary_rows = []
    performances: List = []
    importance_scores_list: List[pd.DataFrame] = []

    while len(current_predictors) > (len(predictant) + 2):
        if verbose:
            print(
                f"Evaluating model with {len(current_predictors)} predictors: "
                f"{', '.join(current_predictors)}"
            )

        model = sce_fit(
            training_data=training_data,
            x=current_predictors,
            y=predictant,
            mfeature=int(round(len(current_predictors) / 2)),
            nmin=nmin,
            ntree=ntree,
            alpha=alpha,
            resolution=resolution,
            verbose=verbose,
            parallel=parallel,
            n_jobs=n_jobs,
            random_state=random_state,
        )

        predictions = model_simulation(model=model, testing_data=testing_data)
        evaluation = sce_model_evaluation(
            testing_data=testing_data,
            training_data=training_data,
            simulations=predictions,
            predictant=predictant,
            digits=3,
        )

        # Extract validation and testing R^2
        if isinstance(evaluation, pd.DataFrame):
            try:
                validation_r2 = float(evaluation.loc["R2", "Validation"])
            except Exception:
                validation_r2 = float("nan")
            try:
                testing_r2 = float(evaluation.loc["R2", "Testing"])
            except Exception:
                testing_r2 = float("nan")
        else:
            # Dict case (multiple predictants) -- average the R2 across predictants.
            val_scores, test_scores = [], []
            for df in evaluation.values():
                try:
                    val_scores.append(float(df.loc["R2", "Validation"]))
                except Exception:
                    pass
                try:
                    test_scores.append(float(df.loc["R2", "Testing"]))
                except Exception:
                    pass
            validation_r2 = float(np.mean(val_scores)) if val_scores else float("nan")
            testing_r2 = float(np.mean(test_scores)) if test_scores else float("nan")

        summary_rows.append(
            {
                "n_predictors": len(current_predictors),
                "predictors": ",".join(current_predictors),
                "validation_r2": validation_r2,
                "testing_r2": testing_r2,
            }
        )

        if isinstance(evaluation, pd.DataFrame):
            performances.append(evaluation)
        else:
            for name, df in evaluation.items():
                performances.append({f"n_{len(current_predictors)}_{name}": df})

        imp_scores = wilks_importance(model=model)
        importance_scores_list.append(imp_scores)

        n_to_remove = min(step, len(current_predictors) - len(predictant))
        ordered = imp_scores.sort_values("Relative_Importance").reset_index(drop=True)
        least_important = ordered["Predictor"].head(n_to_remove).tolist()
        current_predictors = [p for p in current_predictors if p not in least_important]

    summary_df = pd.DataFrame(
        summary_rows,
        columns=["n_predictors", "predictors", "validation_r2", "testing_r2"],
    )
    return {
        "summary": summary_df,
        "performances": performances,
        "importance_scores": importance_scores_list,
    }


def plot_rfe(
    rfe_result: dict,
    main: Optional[str] = None,
    col_validation: str = "blue",
    col_testing: str = "red",
    marker: str = "o",
    linewidth: float = 2.0,
    markersize: float = 8.0,
    fontsize: float = 12.0,
    legend_pos: str = "lower center",
    ax=None,
):
    """Plot validation and testing R^2 versus number of predictors."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plot_rfe; install with `pip install matplotlib`"
        ) from exc

    if not isinstance(rfe_result, dict) or "summary" not in rfe_result:
        raise ValueError("rfe_result must be a dict with a 'summary' DataFrame")
    summary = rfe_result["summary"]
    required = {"n_predictors", "validation_r2", "testing_r2"}
    if not required.issubset(summary.columns):
        raise ValueError(
            "rfe_result['summary'] must contain n_predictors, validation_r2 and testing_r2 columns"
        )
    n_predictors = summary["n_predictors"].to_numpy(dtype=float)
    validation_r2 = summary["validation_r2"].to_numpy(dtype=float)
    testing_r2 = summary["testing_r2"].to_numpy(dtype=float)
    if np.all(np.isnan(validation_r2)) and np.all(np.isnan(testing_r2)):
        raise ValueError("No valid R2 values found in the RFE results")

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        n_predictors,
        validation_r2,
        marker=marker,
        color=col_validation,
        linewidth=linewidth,
        markersize=markersize,
        label="Validation",
    )
    ax.plot(
        n_predictors,
        testing_r2,
        marker=marker,
        color=col_testing,
        linewidth=linewidth,
        markersize=markersize,
        label="Testing",
    )
    ax.set_xlabel("Number of Predictors", fontsize=fontsize)
    ax.set_ylabel("$R^2$", fontsize=fontsize)
    if main:
        ax.set_title(main, fontsize=fontsize)
    ax.invert_xaxis()
    ax.legend(loc=legend_pos, fontsize=fontsize, frameon=False)
    ax.tick_params(labelsize=fontsize)
    return ax
