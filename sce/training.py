"""
Tree-training routines for Stepwise Cluster Analysis.

This module is a direct port of ``R/Training.R`` from the R package. It
implements:

* :func:`wilks_statistic` -- Wilks' lambda statistic between two groups.
* :func:`find_best_split` / :func:`find_best_split_iterative` -- search a
  sorted predictor column for the best (lowest Wilks) split point.
* :func:`do_cluster` -- the top-level cut/merge loop that builds a single
  SCA tree.

Notes
-----
* In the R code the tree is built using 1-based indexing into the input
  matrices. Internally we keep the 1-based row/column ids in the
  ``Tree`` matrix so the tree representation is compatible with the
  original R objects (e.g. the columns are
  ``[NID, xCol, xVal, lfNID, rtNID, lfMat, rtMat, wilk_min]``).
* The ``Map`` matrix stores the leaf-node prediction (one row per
  ``NID``; non-leaf rows are zero).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import f as f_dist

from .wilks_batch import batched_wilks_along_splits, wilks_statistic_arrays


# ---------------------------------------------------------------------------
# Wilks' lambda
# ---------------------------------------------------------------------------
def wilks_statistic(top_matrix: np.ndarray, bot_matrix: np.ndarray, nmin: int) -> float:
    """Return the Wilks' lambda between two response sub-matrices.

    Parameters
    ----------
    top_matrix, bot_matrix : ndarray
        Two row partitions of the response matrix (each ``n_i`` x ``p``).
    nmin : int
        Minimum-leaf-size parameter.

    Returns
    -------
    float
        The Wilks' lambda value, following the conventions of the R
        implementation (returns ``0``, ``1`` or ``-1`` for degenerate
        determinants).
    """
    n_top = top_matrix.shape[0]
    n_bot = bot_matrix.shape[0]
    p = top_matrix.shape[1]

    if (n_top + n_bot) <= (p + nmin):
        return 0.0

    top_mean = top_matrix.mean(axis=0, keepdims=True)
    bot_mean = bot_matrix.mean(axis=0, keepdims=True)

    diff = top_mean - bot_mean
    between = (n_top * n_bot) / (n_top + n_bot) * (diff.T @ diff)

    top_centered = top_matrix - top_mean
    bot_centered = bot_matrix - bot_mean
    within = top_centered.T @ top_centered + bot_centered.T @ bot_centered

    det_within = np.linalg.det(within)
    det_total = np.linalg.det(within + between)

    if det_total == 0:
        if det_within < 0:
            return -1.0
        if det_within > 0:
            return 1.0
        return 0.0

    return float(det_within / det_total)


# ---------------------------------------------------------------------------
# Best-split search
# ---------------------------------------------------------------------------
def _wilks_along_splits(
    sorted_y: np.ndarray,
    split_points: np.ndarray,
    nmin: int,
) -> np.ndarray:
    """Batched Wilks' lambda at every candidate split (vectorised NumPy)."""
    return batched_wilks_along_splits(sorted_y, split_points, nmin)


def find_best_split(
    sorted_y: np.ndarray,
    start: int,
    end: int,
    nmin: int,
) -> Dict[str, float]:
    """Full search for the best split between rows ``start`` and ``end``.

    ``start`` and ``end`` follow the 1-based, inclusive convention of the R
    implementation. The function returns ``{'wilks': value, 'split': k}``
    where ``k`` is the 1-based split index (rows ``1..k`` go to the left).
    """
    n = sorted_y.shape[0]
    split_points = np.arange(start, end + 1, dtype=int)
    wilks_values = _wilks_along_splits(sorted_y, split_points, nmin)

    valid = (wilks_values > 0) & (wilks_values < 1)
    if np.any(valid):
        valid_idx = np.where(valid)[0]
        best_idx = valid_idx[np.argmin(wilks_values[valid_idx])]
        return {"wilks": float(wilks_values[best_idx]), "split": int(split_points[best_idx])}

    if np.any(wilks_values == 0):
        mid = split_points[len(split_points) // 2]
        return {"wilks": 0.0, "split": int(mid)}

    mid = split_points[len(split_points) // 2]
    return {"wilks": 1.0, "split": int(mid)}


def find_best_split_iterative(
    sorted_y: np.ndarray,
    nmin: int,
    resolution: int,
    patience: int = 20,
    improvement_threshold: float = 0.01,
) -> Dict[str, float]:
    """Iteratively refine the best split for large samples.

    This mirrors the R ``find_best_split_iterative`` helper. ``resolution``
    controls how many split points are sampled per iteration; the algorithm
    stops once the candidate set is smaller than the resolution or no
    meaningful improvement is observed.
    """
    n = sorted_y.shape[0]

    current_indices = np.arange(1, n, dtype=int)  # 1..n-1 (1-based)
    best_split = n // 2
    best_wilks = 1.0
    no_improvement = 0
    previous_mean_wilks = 1.0
    iteration = 0

    while len(current_indices) > resolution and len(current_indices) > nmin:
        iteration += 1

        selected = np.round(np.linspace(0, len(current_indices) - 1, resolution)).astype(int)
        split_points = current_indices[selected]

        wilks_values = _wilks_along_splits(sorted_y, split_points, nmin)

        valid = (wilks_values > 0) & (wilks_values < 1)
        valid_indices_local = np.where(valid)[0]
        if valid_indices_local.size == 0:
            return {
                "wilks": 0.0,
                "split": int(current_indices[len(current_indices) // 2]),
            }
        valid_wilks = wilks_values[valid_indices_local]

        mean_wilks = float(np.mean(valid_wilks))
        # R uses sample sd (ddof=1)
        sd_wilks = float(np.std(valid_wilks, ddof=1)) if valid_wilks.size > 1 else 0.0
        threshold = mean_wilks - 0.5 * sd_wilks
        promising_mask = valid_wilks < threshold
        promising_points = valid_indices_local[promising_mask]

        if promising_points.size == 0:
            break

        # Early-stopping check
        if iteration > 1:
            improvement = (
                (previous_mean_wilks - mean_wilks) / previous_mean_wilks
                if previous_mean_wilks > 0
                else 0.0
            )
            if improvement < improvement_threshold:
                no_improvement += 1
            else:
                no_improvement = 0
            if no_improvement >= patience:
                break
        previous_mean_wilks = mean_wilks

        promising_points = np.sort(promising_points)
        new_indices: List[int] = []
        m = len(promising_points)
        for i, point_idx in enumerate(promising_points):
            left_boundary = (
                max(0, promising_points[i] - 1) if i == 0 else promising_points[i - 1]
            )
            right_boundary = (
                min(len(split_points) - 1, promising_points[i] + 1)
                if i == m - 1
                else promising_points[i + 1]
            )
            region_start = int(split_points[left_boundary]) + 1
            region_end = int(split_points[right_boundary]) - 1
            region_start = max(1, region_start)
            region_end = min(n - 1, region_end)
            if region_end >= region_start:
                new_indices.extend(range(region_start, region_end + 1))

        if not new_indices:
            break
        new_indices_arr = np.unique(np.array(new_indices, dtype=int))

        current_best = int(np.argmin(valid_wilks))
        if valid_wilks[current_best] < best_wilks:
            best_wilks = float(valid_wilks[current_best])
            best_split = int(split_points[valid_indices_local[current_best]])

        if len(new_indices_arr) >= len(current_indices):
            break
        current_indices = new_indices_arr

    # Final detailed search on the remaining candidates
    final_wilks = _wilks_along_splits(sorted_y, current_indices, nmin)
    valid_final = (final_wilks > 0) & (final_wilks < 1)
    valid_final_idx = np.where(valid_final)[0]
    if valid_final_idx.size > 0:
        final_best = valid_final_idx[np.argmin(final_wilks[valid_final_idx])]
        if final_wilks[final_best] < best_wilks:
            best_wilks = float(final_wilks[final_best])
            best_split = int(current_indices[final_best])
    else:
        return {
            "wilks": 0.0,
            "split": int(current_indices[len(current_indices) // 2]),
        }

    return {"wilks": float(best_wilks), "split": int(best_split)}


# ---------------------------------------------------------------------------
# Min-Wilks evaluation across all predictor columns
# ---------------------------------------------------------------------------
def _min_wilks(data: Dict[str, Any], rowids: np.ndarray, resolution: int) -> Dict[str, Any]:
    """Find the column / split point that minimises Wilks' lambda."""
    n_rows = rowids.shape[0]
    p_y = data["n_sample_y_cols"]
    p_x = data["n_sample_x_cols"]
    nmin = data["nmin"]

    if n_rows <= (p_y + nmin):
        return {
            "min_wilks_value": 0.0,
            "col_id": 0,
            "x_value": 0.0,
            "left_rowids": np.empty((0, 1), dtype=int),
            "right_rowids": np.empty((0, 1), dtype=int),
        }

    rowids_np = np.asarray(rowids, dtype=np.int64)
    idx = rowids_np.flatten() - 1
    y_matrix = data["o_sample_data_y"][idx, :]

    results = np.full((p_x, 4), np.inf)

    for icol in range(p_x):
        col_values = data["o_sample_data_x"][idx, icol]
        order = np.argsort(col_values, kind="stable")
        sorted_y = y_matrix[order, :]
        sorted_x = col_values[order]
        n = sorted_y.shape[0]

        if n > resolution:
            best = find_best_split_iterative(sorted_y, nmin, resolution)
        elif n <= 1:
            best = {"wilks": 0.0, "split": 0}
        else:
            best = find_best_split(sorted_y, 1, n - 1, nmin)

        split_1based = int(best["split"])
        split_1based = max(1, min(split_1based, n - 1))
        results[icol, 0] = best["wilks"]
        results[icol, 1] = icol + 1
        results[icol, 2] = float(sorted_x[split_1based - 1])
        results[icol, 3] = split_1based

    best_col = int(np.argmin(results[:, 0]))
    best_row = results[best_col, :]

    col_values = data["o_sample_data_x"][idx, best_col]
    order = np.argsort(col_values, kind="stable")
    split_1based = int(best_row[3])
    left_rowids = rowids_np[order[:split_1based]].reshape(-1, 1)
    right_rowids = rowids_np[order[split_1based:]].reshape(-1, 1)

    return {
        "min_wilks_value": float(best_row[0]),
        "col_id": int(best_row[1]),
        "x_value": float(best_row[2]),
        "left_rowids": left_rowids,
        "right_rowids": right_rowids,
    }


def _cal_chk_f(data: Dict[str, Any], min_wilks_list: Dict[str, Any]) -> int:
    """F-test that decides whether a candidate split should be accepted."""
    n_left = min_wilks_list["left_rowids"].shape[0]
    n_right = min_wilks_list["right_rowids"].shape[0]
    p_y = data["n_sample_y_cols"]
    nmin = data["nmin"]

    if (n_left + n_right) <= (p_y + nmin):
        return 0

    wilks = min_wilks_list["min_wilks_value"]
    if wilks is None or (isinstance(wilks, float) and np.isnan(wilks)):
        return 1
    if wilks == 0:
        return 0  # mirrors R behaviour after the 2024 patch (no cut)
    if wilks < 0 or wilks > 1:
        return 1

    df_num = p_y
    df_den = n_left + n_right - p_y - 1
    if df_den <= 0:
        return 0
    f_value = ((1 - wilks) / wilks) * (df_den / df_num)
    f_crit = f_dist.ppf(1 - data["n_alpha"], df_num, df_den)
    return 1 if f_value >= f_crit else 0


# ---------------------------------------------------------------------------
# Tree-node bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class _Node:
    """Internal node record used during cut/merge tree building."""

    id: int
    col_index: int = 0
    value: float = 0.0
    left: int = 0
    right: int = 0
    rowids_matrix: Optional[np.ndarray] = None
    left_mat: int = 0
    right_mat: int = 0
    wilk_min: float = 0.0
    lfMat: int = 0
    rtMat: int = 0


def _checkif_leaf(data: Dict[str, Any], node_id: int) -> bool:
    """Mark ``node_id`` as a leaf when it cannot be split further."""
    tree: List[_Node] = data["o_output_tree"]
    if node_id - 1 >= len(tree):
        return True
    node = tree[node_id - 1]
    if node is None or node.rowids_matrix is None or node.rowids_matrix.size == 0:
        if node is not None:
            node.left = node.right = -1
            node.left_mat = node.right_mat = -1
            node.wilk_min = 0
        return True

    if node.rowids_matrix.shape[0] <= (data["n_sample_y_cols"] + data["nmin"]):
        node.left = node.right = -1
        node.left_mat = node.right_mat = -1
        node.wilk_min = 0
        return True

    if node.left == -1 and node.right == -1:
        return True

    return False


def _process_node(
    data: Dict[str, Any],
    node_id: int,
    max_merge_iter: int,
    resolution: int,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Cut/merge loop equivalent to ``f_processnode`` in the R code."""
    if _checkif_leaf(data, node_id):
        return data

    cut_stack: List[int] = [node_id]
    merge_stack: List[int] = []

    data["n_flag_cut"] = 1
    while data["n_flag_cut"] == 1:
        data["n_flag_cut"] = 0

        # ----- Cutting phase -----
        while cut_stack:
            node_cut = cut_stack[-1]
            if _checkif_leaf(data, node_cut):
                merge_stack.append(node_cut)
                cut_stack.pop()
                continue

            current_node: _Node = data["o_output_tree"][node_cut - 1]
            min_wilks_list = _min_wilks(data, current_node.rowids_matrix, resolution)
            cut_flag = _cal_chk_f(data, min_wilks_list)

            if verbose:
                print(
                    f"Cutting Node {node_cut}: Wilks' lambda = "
                    f"{min_wilks_list['min_wilks_value']:.4f}, Cut Flag = {cut_flag}"
                )

            if cut_flag == 1 and data["merge_iter"] <= max_merge_iter:
                new_left_id = len(data["o_output_tree"]) + 1
                new_right_id = new_left_id + 1

                current_node.col_index = min_wilks_list["col_id"]
                current_node.value = min_wilks_list["x_value"]
                current_node.left = new_left_id
                current_node.right = new_right_id
                current_node.wilk_min = min_wilks_list["min_wilks_value"]
                current_node.lfMat = min_wilks_list["left_rowids"].shape[0]
                current_node.rtMat = min_wilks_list["right_rowids"].shape[0]

                data["o_output_tree"].append(
                    _Node(
                        id=new_left_id,
                        rowids_matrix=min_wilks_list["left_rowids"],
                    )
                )
                data["o_output_tree"].append(
                    _Node(
                        id=new_right_id,
                        rowids_matrix=min_wilks_list["right_rowids"],
                    )
                )

                data["n_cut_times"] += 1
                cut_stack.pop()
                cut_stack.append(new_left_id)
                cut_stack.append(new_right_id)
                data["n_flag_cut"] = 1

            elif cut_flag == 0 and data["merge_iter"] <= max_merge_iter:
                current_node.left = current_node.right = -1
                current_node.left_mat = current_node.right_mat = -1
                current_node.wilk_min = 0
                merge_stack.append(node_cut)
                cut_stack.pop()

            else:
                # ``merge_iter`` is exhausted: mark the node as a leaf and
                # move it to the merge stack so it does not get stuck in
                # the cut stack forever. This mirrors the R control flow
                # where the next iteration's ``f_checkif_leaf`` would
                # push the same node into the merge stack via the leaf
                # branch above.
                current_node.left = current_node.right = -1
                current_node.left_mat = current_node.right_mat = -1
                current_node.wilk_min = 0
                merge_stack.append(node_cut)
                cut_stack.pop()
                data["n_flag_cut"] = 0

        # ----- Merging phase -----
        if merge_stack:
            data["n_flag_merge"] = 1
            while data["n_flag_merge"] == 1:
                data["n_flag_merge"] = 0
                n_bot = 0  # index into merge_stack (0-based)

                while len(merge_stack) > n_bot:
                    imerge_a = len(merge_stack) - 1
                    node_a = merge_stack[imerge_a]

                    merged = False
                    for imerge_b in range(imerge_a - 1, n_bot - 1, -1):
                        node_b = merge_stack[imerge_b]
                        na_node: _Node = data["o_output_tree"][node_a - 1]
                        nb_node: _Node = data["o_output_tree"][node_b - 1]

                        n_a = na_node.rowids_matrix.shape[0]
                        n_b = nb_node.rowids_matrix.shape[0]
                        thr = data["n_sample_y_cols"] + data["nmin"]
                        if n_a <= thr or n_b <= thr:
                            continue

                        a_idx = na_node.rowids_matrix.flatten() - 1
                        b_idx = nb_node.rowids_matrix.flatten() - 1
                        top_mat = data["o_sample_data_y"][a_idx, :]
                        bot_mat = data["o_sample_data_y"][b_idx, :]
                        wilks = wilks_statistic_arrays(
                            top_mat, bot_mat, data["nmin"]
                        )

                        temp_list = {
                            "min_wilks_value": wilks,
                            "col_id": 0,
                            "x_value": 0.0,
                            "left_rowids": na_node.rowids_matrix,
                            "right_rowids": nb_node.rowids_matrix,
                        }
                        merge_flag = _cal_chk_f(data, temp_list)

                        if merge_flag == 0:
                            # Merge accepted
                            new_id = len(data["o_output_tree"]) + 1
                            if verbose:
                                print(
                                    f"Merging nodes {node_a} and {node_b} "
                                    f"into new node {new_id}"
                                )
                            new_rows = np.vstack(
                                [na_node.rowids_matrix, nb_node.rowids_matrix]
                            )
                            data["o_output_tree"].append(
                                _Node(id=new_id, rowids_matrix=new_rows)
                            )

                            na_node.left = new_id
                            na_node.right = new_id
                            na_node.left_mat = -1
                            na_node.right_mat = -1
                            na_node.wilk_min = 0

                            nb_node.left = new_id
                            nb_node.right = new_id

                            merge_stack[imerge_b] = new_id
                            merge_stack.pop(imerge_a)
                            data["n_merge_times"] += 1
                            data["n_flag_merge"] = 1
                            merged = True
                            break

                    if merged:
                        break
                    else:
                        # Could not merge ``node_a`` with anything; swap to
                        # the bottom of the merge stack so we move on.
                        merge_stack[imerge_a], merge_stack[n_bot] = (
                            merge_stack[n_bot],
                            merge_stack[imerge_a],
                        )
                        n_bot += 1

            # All merged nodes go back into the cut stack
            cut_stack = list(merge_stack)
            merge_stack = []
            data["merge_iter"] += 1

    return data


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------
def _init(data: Dict[str, Any]) -> Dict[str, Any]:
    """Initialise the internal book-keeping structures."""
    n = data["n_sample_size"]
    p = data["n_sample_x_cols"]

    data["o_output_tree"] = [
        _Node(
            id=1,
            rowids_matrix=np.arange(1, n + 1).reshape(-1, 1),
        )
    ]
    data["n_cut_times"] = 0
    data["n_merge_times"] = 0
    data["merge_iter"] = 0
    data["n_leafnodes_count"] = 0
    data["n_flag_cut"] = 0
    data["n_flag_merge"] = 0
    return data


def _finalise_tree(data: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the internal node list into the ``Tree`` / ``Map`` matrices."""
    tree = data["o_output_tree"]
    n_y = data["n_sample_y_cols"]

    n_nodes = len(tree)
    results_matrix = np.zeros((n_nodes, 8))

    n_map_cols = n_y  # only "mean" map-value supported (matches R default)
    y_matrix = np.zeros((n_nodes, n_map_cols))

    leaf_count = 0
    for idx, node in enumerate(tree):
        results_matrix[idx, 0] = node.id
        results_matrix[idx, 1] = node.col_index
        results_matrix[idx, 2] = node.value
        results_matrix[idx, 3] = node.left
        results_matrix[idx, 4] = node.right

        if node.left == node.right:
            if node.left == -1:
                results_matrix[idx, 5] = -1
                results_matrix[idx, 6] = -1
            else:
                merged_size = tree[node.left - 1].rowids_matrix.shape[0]
                results_matrix[idx, 5] = merged_size
                results_matrix[idx, 6] = merged_size
        else:
            results_matrix[idx, 5] = -1 if node.left == -1 else node.lfMat
            results_matrix[idx, 6] = -1 if node.right == -1 else node.rtMat

        results_matrix[idx, 7] = node.wilk_min if node.wilk_min is not None else 1.0

        if node.left == -1 and node.right == -1 and node.rowids_matrix is not None:
            leaf_count += 1
            row_ids = node.rowids_matrix.flatten() - 1
            leaf_y = data["o_sample_data_y"][row_ids, :]
            y_matrix[node.id - 1, :] = leaf_y.mean(axis=0)

    data["Tree"] = np.asarray(results_matrix, dtype=float)
    data["Map"] = np.asarray(y_matrix, dtype=float)
    data["totalNodes"] = n_nodes
    data["leafNodes"] = leaf_count
    data["cuttingActions"] = data["n_cut_times"]
    data["mergingActions"] = data["n_merge_times"]
    return data


def do_cluster(
    data: Dict[str, Any],
    nmin: int,
    resolution: int,
    verbose: bool = False,
    max_merge_iter: int = 10,
) -> Dict[str, Any]:
    """Build a single SCA tree given the prepared ``data`` dictionary."""
    data = _init(data)
    data = _process_node(data, 1, max_merge_iter, resolution, verbose)
    data = _finalise_tree(data)
    return data
