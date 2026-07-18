"""
SCE: Stepwise Clustered Ensemble (Python implementation).

Python port of the R package ``SCE`` (v1.1.4) by Kailong Li.

The package provides:

* :func:`sca` / :class:`SCA` -- single-tree Stepwise Cluster Analysis.
* :func:`sce` / :class:`SCE` -- ensemble of SCA trees with bootstrap
  aggregation and out-of-bag weighting.
* :func:`predict`, :func:`importance`, :func:`evaluate` -- generic helpers
  that dispatch on the model type.
* :func:`rfe_sce` and :func:`plot_rfe` -- recursive feature elimination.

Reference
---------
Li, K., Huang, G., & Baetz, B. (2021). Development of a Wilks feature
importance method with improved variable rankings for supporting
hydrological inference and modelling. *Hydrology and Earth System
Sciences*, 25(9), 4947-4966. https://doi.org/10.5194/hess-25-4947-2021
"""

from .sca import SCA, sca, sca_tree_predict
from .sce import SCE, sce
from .model_simulation import (
    model_simulation,
    sce_prediction,
    training_prediction,
    oob_validation,
)
from .model_evaluation import (
    gof,
    sca_model_evaluation,
    sce_model_evaluation,
)
from .wilks_importance import wilks_importance, sca_importance
from .rfe import rfe_sce, plot_rfe
from .generics import predict, importance, evaluate, summary
from .datasets import (
    load_streamflow_training_10var,
    load_streamflow_testing_10var,
    load_streamflow_training_22var,
    load_streamflow_testing_22var,
    load_air_quality_training,
    load_air_quality_testing,
)

__all__ = [
    # Models
    "SCA",
    "SCE",
    "sca",
    "sce",
    # Tree-level helpers
    "sca_tree_predict",
    # Ensemble prediction helpers
    "model_simulation",
    "sce_prediction",
    "training_prediction",
    "oob_validation",
    # Evaluation
    "gof",
    "sca_model_evaluation",
    "sce_model_evaluation",
    # Importance
    "wilks_importance",
    "sca_importance",
    # RFE
    "rfe_sce",
    "plot_rfe",
    # Generics
    "predict",
    "importance",
    "evaluate",
    "summary",
    # Datasets
    "load_streamflow_training_10var",
    "load_streamflow_testing_10var",
    "load_streamflow_training_22var",
    "load_streamflow_testing_22var",
    "load_air_quality_training",
    "load_air_quality_testing",
]

__version__ = "1.1.4"
