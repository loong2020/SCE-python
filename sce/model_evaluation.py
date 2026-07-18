"""
Goodness-of-fit metrics and model-evaluation helpers
(port of ``R/Model_evaluation.R``).
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence, Union

import numpy as np
import pandas as pd


def _rsq(obs: np.ndarray, sim: np.ndarray) -> float:
    """R^2 of a univariate OLS regression of ``sim`` on ``obs`` (matches R)."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    if obs.size < 2 or np.var(obs) == 0:
        return float("nan")
    # Equivalent to summary(lm(y ~ x))$r.squared = cor(x, y)^2
    r = np.corrcoef(obs, sim)[0, 1]
    return float(r * r)


def _nse(obs: np.ndarray, sim: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    denom = float(np.sum((obs - obs.mean()) ** 2))
    if denom == 0:
        return float("nan")
    return 1.0 - float(np.sum((obs - sim) ** 2)) / denom


def _kge(obs: np.ndarray, sim: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    if obs.size < 2:
        return float("nan")
    r = float(np.corrcoef(obs, sim)[0, 1])
    obs_sd = float(np.std(obs, ddof=1))
    sim_sd = float(np.std(sim, ddof=1))
    obs_mean = float(obs.mean())
    sim_mean = float(sim.mean())
    if obs_sd == 0 or obs_mean == 0:
        return float("nan")
    alpha = sim_sd / obs_sd
    beta = sim_mean / obs_mean
    return 1.0 - float(np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def gof(
    obs: Union[Sequence[float], np.ndarray, pd.Series],
    sim: Union[Sequence[float], np.ndarray, pd.Series],
    digits: int = 4,
) -> pd.DataFrame:
    """Return MAE, RMSE, NSE, Log.NSE, R2 and KGE in a one-column DataFrame.

    Zeros (or negatives) are clamped to ``1e-4`` before computing the
    log-NSE so the result is well-defined, matching the R implementation.
    """
    obs_arr = np.asarray(obs, dtype=float).flatten()
    sim_arr = np.asarray(sim, dtype=float).flatten()

    valid = ~np.isnan(obs_arr) & ~np.isnan(sim_arr)
    obs_arr = obs_arr[valid]
    sim_arr = sim_arr[valid]

    obs_arr = np.where(obs_arr <= 0, 1e-4, obs_arr)
    sim_arr = np.where(sim_arr <= 0, 1e-4, sim_arr)

    mae = float(np.mean(np.abs(obs_arr - sim_arr)))
    rmse = float(np.sqrt(np.mean((obs_arr - sim_arr) ** 2)))
    nse = _nse(obs_arr, sim_arr)
    log_nse = _nse(np.log(obs_arr), np.log(sim_arr))
    r2 = _rsq(obs_arr, sim_arr)
    kge = _kge(obs_arr, sim_arr)

    values = np.array([mae, rmse, nse, log_nse, r2, kge], dtype=float)
    rounded = np.round(values, decimals=digits)
    return pd.DataFrame(
        {"GOF": rounded},
        index=["mae", "rmse", "nse", "Log.NSE", "R2", "kge"],
    )


def _check_predictants(predictant: Sequence[str], columns: Iterable[str], name: str) -> None:
    missing = [p for p in predictant if p not in set(columns)]
    if missing:
        raise ValueError(
            f"The following predictants are not found in {name}: {', '.join(missing)}"
        )


def sca_model_evaluation(
    testing_data: pd.DataFrame,
    simulations: pd.DataFrame,
    predictant: Sequence[str],
    digits: int = 3,
):
    """Return per-predictant Testing GOF for a single SCA tree."""
    if not (isinstance(predictant, (list, tuple)) and len(predictant) > 0):
        raise ValueError("predictant must be a non-empty character vector")
    _check_predictants(predictant, testing_data.columns, "testing_data")
    if len(testing_data) != len(simulations):
        raise ValueError(
            "The number of rows in testing_data must equal the number of rows in simulations"
        )

    results = {}
    for pred in predictant:
        g = gof(testing_data[pred].to_numpy(), simulations[pred].to_numpy(), digits=digits)
        g = g.rename(columns={"GOF": "Testing"})
        results[pred] = g
    if len(predictant) == 1:
        return results[predictant[0]]
    return results


def sce_model_evaluation(
    testing_data: pd.DataFrame,
    training_data: pd.DataFrame,
    simulations: Mapping[str, pd.DataFrame],
    predictant: Sequence[str],
    digits: int = 3,
):
    """Return per-predictant Training / Validation / Testing GOF."""
    needed = {"Training", "Validation", "Testing"}
    if not (isinstance(simulations, Mapping) and needed.issubset(simulations.keys())):
        raise ValueError(
            "simulations must be a dict with 'Training', 'Validation' and 'Testing' components"
        )
    if not (isinstance(predictant, (list, tuple)) and len(predictant) > 0):
        raise ValueError("predictant must be a non-empty character vector")
    _check_predictants(predictant, testing_data.columns, "testing_data")
    for pred in predictant:
        for split in ("Training", "Validation", "Testing"):
            if pred not in simulations[split].columns:
                raise ValueError(f"predictant '{pred}' not found in {split} simulations")
    if len(training_data) != len(simulations["Training"]):
        raise ValueError(
            "The number of rows in training_data must equal the rows in the Training simulations"
        )
    if len(training_data) != len(simulations["Validation"]):
        raise ValueError(
            "The number of rows in training_data must equal the rows in the Validation simulations"
        )
    if len(testing_data) != len(simulations["Testing"]):
        raise ValueError(
            "The number of rows in testing_data must equal the rows in the Testing simulations"
        )

    results = {}
    for pred in predictant:
        training_gof = gof(
            training_data[pred].to_numpy(),
            simulations["Training"][pred].to_numpy(),
            digits=digits,
        )
        validation_gof = gof(
            training_data[pred].to_numpy(),
            simulations["Validation"][pred].to_numpy(),
            digits=digits,
        )
        testing_gof = gof(
            testing_data[pred].to_numpy(),
            simulations["Testing"][pred].to_numpy(),
            digits=digits,
        )
        combined = pd.DataFrame(
            {
                "Training": training_gof["GOF"].values,
                "Validation": validation_gof["GOF"].values,
                "Testing": testing_gof["GOF"].values,
            },
            index=training_gof.index,
        )
        results[pred] = combined

    if len(predictant) == 1:
        return results[predictant[0]]
    return results
