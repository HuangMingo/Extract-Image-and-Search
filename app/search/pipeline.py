from __future__ import annotations

import numpy as np

from .config import DEFAULT_CONFIG, FEATURE_ORDER, FeatureConfig
from .extractors import EXTRACTORS
from .models import FeatureResult, FeatureVector, PreparedImage


def extract_feature_groups(
    prepared: PreparedImage, *, config: FeatureConfig = DEFAULT_CONFIG,
) -> dict[str, FeatureVector]:
    """Extract and L2-normalize the five configured feature groups."""
    return {name: EXTRACTORS[name](prepared, config) for name in FEATURE_ORDER}


def build_combined_vector(
    vectors: dict[str, FeatureVector], *, config: FeatureConfig = DEFAULT_CONFIG,
) -> np.ndarray | None:
    """Concatenate groups scaled by sqrt(weight); reject invalid groups."""
    if not all(vectors[name].valid for name in FEATURE_ORDER):
        return None
    return np.concatenate([
        np.sqrt(config.weight_map[name]) * vectors[name].l2_values
        for name in FEATURE_ORDER
    ]).astype(np.float32)


def extract_features(
    prepared: PreparedImage,
    *,
    config: FeatureConfig = DEFAULT_CONFIG,
    metadata: dict | None = None,
) -> FeatureResult:
    vectors = extract_feature_groups(prepared, config=config)
    combined = build_combined_vector(vectors, config=config)
    return FeatureResult(
        config.schema_version,
        config.config_version,
        config.extractor_version,
        config.fingerprint,
        vectors,
        combined,
        list(FEATURE_ORDER),
        metadata or {},
        list(prepared.warnings),
    )
