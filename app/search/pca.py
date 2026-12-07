"""Fit PCA on combined database vectors and reuse it for queries."""
from __future__ import annotations

import numpy as np

from .config import COMBINED_FEATURE_DIM


def fit_pca(combined: np.ndarray, *, target_pca_dim: int = 128):
    """Return mean and principal axes, limited by the centered data rank."""
    matrix = np.asarray(combined, dtype=np.float32)
    if (matrix.ndim != 2 or matrix.shape[0] < 2
            or matrix.shape[1] != COMBINED_FEATURE_DIM
            or not np.isfinite(matrix).all()):
        raise ValueError('PCA requires at least two finite combined feature vectors.')
    if not isinstance(target_pca_dim, int) or target_pca_dim < 1:
        raise ValueError('PCA target dimension must be a positive integer.')
    mean = matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = matrix - mean
    gram = centered @ centered.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram.astype(np.float64))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    threshold = max(1e-12, float(eigenvalues[0]) * 1e-10)
    count = min(target_pca_dim, matrix.shape[0] - 1,
                int(np.count_nonzero(eigenvalues > threshold)))
    if count < 1:
        raise ValueError('Cannot fit PCA: data has no variance.')
    components = (
        (eigenvectors[:, :count].T @ centered.astype(np.float64))
        / np.sqrt(eigenvalues[:count])[:, None]
    ).astype(np.float32)
    return mean, components


def transform_with_pca(values: np.ndarray, mean: np.ndarray,
                       components: np.ndarray) -> np.ndarray:
    """Project one vector or a batch using the already fitted PCA model."""
    values = np.asarray(values, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    components = np.asarray(components, dtype=np.float32)
    if (values.ndim not in (1, 2) or mean.ndim != 1
            or components.ndim != 2 or components.shape[0] < 1
            or values.shape[-1] != mean.size
            or components.shape[1] != mean.size
            or not all(np.isfinite(x).all() for x in (values, mean, components))):
        raise ValueError('PCA vectors and model must have matching dimensions and finite values.')
    return ((values - mean) @ components.T).astype(np.float32)
