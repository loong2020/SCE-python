"""
Example dataset loaders.

Bundled example datasets live under ``sce/data/`` as ``*.rda`` files
(also accepts ``*.csv`` / ``*.RData``). Loaders return
:class:`pandas.DataFrame` objects with the same column names as the
R package datasets.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

_PKG_DATA_DIR = Path(__file__).resolve().parent / "data"


def _candidate_paths(name: str, search_dirs: Iterable[Path]):
    for d in search_dirs:
        yield d / f"{name}.csv"
        yield d / f"{name}.rda"
        yield d / f"{name}.RData"


def _load_dataset(name: str, data_dir: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Locate ``name``.{csv,rda,RData} and return a DataFrame."""
    search_dirs: list[Path] = []
    if data_dir is not None:
        search_dirs.append(Path(data_dir))
    search_dirs.append(_PKG_DATA_DIR)

    for path in _candidate_paths(name, search_dirs):
        if path.exists():
            if path.suffix.lower() == ".csv":
                return pd.read_csv(path)
            return _load_rda(path, name)

    raise FileNotFoundError(
        f"Could not find dataset '{name}' in: "
        + ", ".join(str(d) for d in search_dirs)
        + ". Expected files under sce/data/ (bundled with the package)."
    )


def _load_rda(path: Path, name: str) -> pd.DataFrame:
    try:
        import pyreadr
    except ImportError as exc:
        raise ImportError(
            "Reading .rda files requires `pyreadr`. Install with "
            "`pip install pyreadr`, or convert the .rda file to .csv "
            "(e.g. write.csv(<obj>, 'file.csv') in R) first."
        ) from exc
    result = pyreadr.read_r(str(path))
    if name in result:
        return result[name]
    # Fall back to the first / only object in the file.
    if not result:
        raise ValueError(f"{path} did not contain any R objects")
    return next(iter(result.values()))


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------
def load_streamflow_training_10var(data_dir: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Streamflow training set (10 predictors)."""
    return _load_dataset("streamflow_training_10var", data_dir)


def load_streamflow_testing_10var(data_dir: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Streamflow testing set (10 predictors)."""
    return _load_dataset("streamflow_testing_10var", data_dir)


def load_streamflow_training_22var(data_dir: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Streamflow training set (22 predictors)."""
    return _load_dataset("streamflow_training_22var", data_dir)


def load_streamflow_testing_22var(data_dir: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Streamflow testing set (22 predictors)."""
    return _load_dataset("streamflow_testing_22var", data_dir)


def load_air_quality_training(data_dir: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Air-quality training set (multivariate predictants)."""
    return _load_dataset("air_quality_training", data_dir)


def load_air_quality_testing(data_dir: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Air-quality testing set (multivariate predictants)."""
    return _load_dataset("air_quality_testing", data_dir)
