"""Normalization of per-group retrieval scores (not feature coordinates)."""
from __future__ import annotations

import numpy as np


def zscore_scores(values, *, axis=-1, eps=1e-12):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Similarity scores must be finite before Z-score normalization.')
    mean = values.mean(axis=axis, keepdims=True)
    std = values.std(axis=axis, keepdims=True, ddof=0)
    return np.divide(values - mean, std, out=np.zeros_like(values), where=std > eps)
