"""
S3-style dispatch helpers.

In R the SCE package exposes generic functions (``predict``, ``importance``,
``evaluate``, ``summary``) that dispatch on the model class. The Python
package provides the same convenience helpers; under the hood they call
the appropriate methods on :class:`~sce.sca.SCA` / :class:`~sce.sce.SCE`.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd


def predict(model, newdata, **kwargs):
    """Generic prediction dispatcher.

    - For :class:`SCA` returns a :class:`pandas.DataFrame` of predictions.
    - For :class:`SCE` returns the ``dict`` from
      :func:`sce.model_simulation.model_simulation`.
    """
    from .sca import SCA, sca_tree_predict
    from .sce import SCE
    from .model_simulation import model_simulation

    if isinstance(model, SCA):
        return sca_tree_predict(model, newdata)
    if isinstance(model, SCE):
        return model_simulation(model, newdata)
    raise TypeError("model must be an SCA or SCE object")


def importance(model, oob_weight: bool = True, digits: int = 2, **kwargs):
    """Generic feature importance dispatcher."""
    from .sca import SCA
    from .sce import SCE
    from .wilks_importance import sca_importance, wilks_importance

    if isinstance(model, SCA):
        return sca_importance(model, digits=digits)
    if isinstance(model, SCE):
        return wilks_importance(model, oob_weight=oob_weight, digits=digits)
    raise TypeError("model must be an SCA or SCE object")


def evaluate(
    model,
    testing_data: pd.DataFrame,
    training_data: Optional[pd.DataFrame] = None,
    digits: int = 3,
    **kwargs,
):
    """Generic evaluation dispatcher."""
    from .sca import SCA, sca_tree_predict
    from .sce import SCE
    from .model_evaluation import sca_model_evaluation, sce_model_evaluation
    from .model_simulation import model_simulation

    if isinstance(model, SCA):
        if training_data is None:
            raise ValueError("training_data is required for evaluation")
        predictant = list(model.YName)
        predictions_testing = sca_tree_predict(model, testing_data)
        predictions_training = sca_tree_predict(model, training_data)
        testing_gof = sca_model_evaluation(
            testing_data=testing_data,
            simulations=predictions_testing,
            predictant=predictant,
            digits=digits,
        )
        training_gof = sca_model_evaluation(
            testing_data=training_data,
            simulations=predictions_training,
            predictant=predictant,
            digits=digits,
        )
        if isinstance(testing_gof, pd.DataFrame):
            return pd.DataFrame(
                {
                    "Training": training_gof["Testing"].values,
                    "Testing": testing_gof["Testing"].values,
                },
                index=training_gof.index,
            )
        # Multi-predictant: return a dict of DataFrames
        out = {}
        for pred in predictant:
            out[pred] = pd.DataFrame(
                {
                    "Training": training_gof[pred]["Testing"].values,
                    "Testing": testing_gof[pred]["Testing"].values,
                },
                index=training_gof[pred].index,
            )
        return out

    if isinstance(model, SCE):
        if training_data is None:
            raise ValueError("training_data is required for evaluation")
        predictant = list(model.predictants)
        simulations = model_simulation(model=model, testing_data=testing_data)
        return sce_model_evaluation(
            testing_data=testing_data,
            training_data=training_data,
            simulations=simulations,
            predictant=predictant,
            digits=digits,
        )

    raise TypeError("model must be an SCA or SCE object")


def summary(model):
    """Generic summary printer."""
    from .sca import SCA
    from .sce import SCE

    if isinstance(model, (SCA, SCE)):
        model.summary()
        return model
    raise TypeError("model must be an SCA or SCE object")
