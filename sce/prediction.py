"""
Tree-level prediction routines (port of ``R/Prediction.R``).

Given a fitted SCA tree (``Tree`` matrix and ``Map`` matrix), the helper
:func:`tree_predict` walks every observation through the tree and returns
the leaf-mean predictions.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _predict_one(tree: np.ndarray, mean_y: np.ndarray, predictor: np.ndarray) -> np.ndarray:
    """Walk a single observation through the tree and return the leaf mean."""
    n_y = mean_y.shape[1]
    out = np.full(n_y, np.nan, dtype=float)

    n_rows = tree.shape[0]
    idx = 0  # 0-based row index into ``tree`` (corresponds to ``NID - 1``)
    while idx < n_rows:
        row = tree[idx]
        left_nid = int(row[3])
        right_nid = int(row[4])

        if left_nid == -1 and right_nid == -1:
            node_id = int(row[0])
            if 1 <= node_id <= mean_y.shape[0]:
                out = mean_y[node_id - 1, :].astype(float)
            break

        col_id = int(row[1])
        if col_id <= 0:
            # Merged node -- follow the left pointer.
            idx = left_nid - 1
            continue

        if predictor[col_id - 1] <= row[2]:
            idx = left_nid - 1
        else:
            idx = right_nid - 1

    return out


def tree_predict(
    tree: np.ndarray,
    mean_y: np.ndarray,
    x_matrix: np.ndarray,
) -> np.ndarray:
    """Predict ``x_matrix`` using the supplied tree / map matrices.

    Parameters
    ----------
    tree : ndarray, shape (n_nodes, 8)
        The ``Tree`` matrix produced by :func:`sce.training.do_cluster`.
    mean_y : ndarray, shape (n_nodes, n_y)
        The ``Map`` matrix (one row per node; non-leaf rows are zero).
    x_matrix : ndarray, shape (n_samples, n_x)
        Predictor matrix ordered to match ``XName``.

    Returns
    -------
    ndarray, shape (n_samples, n_y)
    """
    if tree.size == 0:
        raise ValueError("Model tree is empty or not properly initialized")
    if mean_y.size == 0:
        raise ValueError("Model map is empty or not properly initialized")

    n_samples = x_matrix.shape[0]
    n_y = mean_y.shape[1]
    out = np.empty((n_samples, n_y), dtype=float)
    for i in range(n_samples):
        out[i, :] = _predict_one(tree, mean_y, x_matrix[i, :])
    return out
