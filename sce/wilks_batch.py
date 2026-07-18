"""
Batched Wilks' lambda computation for split search.

Evaluates many candidate split points in one vectorised NumPy pass using
cumulative scatter matrices:

    SS_top(k)  = sum_{i<k} y_i y_i^T - k * mu_top mu_top^T
    SS_bot(k)  = sum_{i>=k} y_i y_i^T - (n-k) * mu_bot mu_bot^T
"""

from __future__ import annotations

import numpy as np


def _batched_outer_cumsum(y: np.ndarray) -> np.ndarray:
    """Return cumulative sum of row outer products, shape (n, p, p)."""
    return np.cumsum(np.einsum("ni,nj->nij", y, y), axis=0)


def batched_wilks_along_splits(
    sorted_y: np.ndarray,
    split_points: np.ndarray,
    nmin: int,
) -> np.ndarray:
    """Wilks' lambda at each 1-based split index in ``split_points``.

    Parameters
    ----------
    sorted_y : array, shape (n, p)
        Response rows sorted by the current predictor.
    split_points : array of int
        1-based split indices (rows ``1..k`` go left, ``k+1..n`` go right).
    nmin : int
        Minimum leaf size parameter (mirrors :func:`wilks_statistic`).

    Returns
    -------
    ndarray, shape (len(split_points),)
        Wilks' lambda per candidate split.
    """
    split_points = np.asarray(split_points, dtype=np.int64).ravel()
    if split_points.size == 0:
        return np.empty(0, dtype=float)

    y = np.asarray(sorted_y, dtype=np.float64)
    n, p = y.shape
    if n < 2:
        return np.zeros(split_points.shape[0], dtype=np.float64)

    cumsum_y = np.cumsum(y, axis=0)
    cum_outer = _batched_outer_cumsum(y)
    total_sum = cumsum_y[-1]
    total_outer = cum_outer[-1]

    idx = split_points - 1
    n_top = split_points.astype(np.float64)
    n_bot = (n - split_points).astype(np.float64)
    n_total = float(n)

    sum_top = cumsum_y[idx]
    sum_bot = total_sum - sum_top
    outer_top = cum_outer[idx]
    outer_bot = total_outer - outer_top

    mean_top = sum_top / n_top[:, None]
    mean_bot = sum_bot / n_bot[:, None]

    mean_top_outer = np.einsum("mi,mj->mij", mean_top, mean_top)
    mean_bot_outer = np.einsum("mi,mj->mij", mean_bot, mean_bot)

    within = (outer_top - n_top[:, None, None] * mean_top_outer) + (
        outer_bot - n_bot[:, None, None] * mean_bot_outer
    )

    diff = mean_top - mean_bot
    between = (n_top * n_bot / n_total)[:, None, None] * np.einsum(
        "mi,mj->mij", diff, diff
    )

    det_within = np.linalg.det(within)
    det_total = np.linalg.det(within + between)

    wilks = np.empty(split_points.shape[0], dtype=np.float64)
    wilks[:] = np.nan

    too_small = (n_top + n_bot) <= (p + nmin)
    wilks = np.where(too_small, 0.0, wilks)

    valid = ~too_small
    if np.any(valid):
        dw = det_within
        dt = det_total
        mask = valid & (dt != 0)
        safe_dt = np.where(mask, dt, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = dw / safe_dt
        wilks = np.where(mask, ratio, wilks)
        wilks = np.where(valid & (dt == 0) & (dw < 0), -1.0, wilks)
        wilks = np.where(valid & (dt == 0) & (dw > 0), 1.0, wilks)
        wilks = np.where(valid & (dt == 0) & (dw == 0), 0.0, wilks)

    leaf_bad = (n_top < nmin) | (n_bot < nmin)
    wilks = np.where(leaf_bad, 0.0, wilks)

    return wilks


def wilks_statistic_arrays(
    top_matrix: np.ndarray,
    bot_matrix: np.ndarray,
    nmin: int,
) -> float:
    """Wilks' lambda for one (top, bottom) partition."""
    top = np.asarray(top_matrix, dtype=np.float64)
    bot = np.asarray(bot_matrix, dtype=np.float64)
    n_top = int(top.shape[0])
    n_bot = int(bot.shape[0])
    p = int(top.shape[1])

    if (n_top + n_bot) <= (p + nmin):
        return 0.0

    top_mean = top.mean(axis=0, keepdims=True)
    bot_mean = bot.mean(axis=0, keepdims=True)
    diff = top_mean - bot_mean
    between = (n_top * n_bot) / (n_top + n_bot) * (diff.T @ diff)
    top_c = top - top_mean
    bot_c = bot - bot_mean
    within = top_c.T @ top_c + bot_c.T @ bot_c

    det_within = float(np.linalg.det(within))
    det_total = float(np.linalg.det(within + between))

    if det_total == 0:
        if det_within < 0:
            return -1.0
        if det_within > 0:
            return 1.0
        return 0.0
    return float(det_within / det_total)
