from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from threading import Lock
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from app.utils.image_utils import resize_and_center
from app.utils.input_files import preserve_uploaded_input
from app.utils.validation import ImageValidationError, load_validated_image

from .artifacts import save_hog_visualization
from .config import DEFAULT_CONFIG, FEATURE_ORDER, FEATURE_DB_COLUMNS
from .index import LocalSearchIndex, SearchItem
from .models import FeatureResult
from .pipeline import extract_features
from .preprocess import prepare_image
from .postgres import PostgresSearchIndex

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def _display_feature_names(value):
    """Use database-facing feature names in public search metadata."""
    if isinstance(value, dict):
        return {FEATURE_DB_COLUMNS.get(key, key): _display_feature_names(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_display_feature_names(item) for item in value]
    return value


def _format_result_caption(match: dict[str, Any]) -> str:
    """Format gallery captions as: #rank filename score."""
    return (
        f"#{int(match['rank'])} "
        f"{Path(str(match['source'])).name} "
        f"{float(match['score']):.6f}"
    )


@dataclass
class SearchOutput:
    query_image: Image.Image
    gallery: list[tuple[str, str]]
    details_json: str
    feature_result: FeatureResult
    preprocessing: str


def standardize_image(image: Image.Image) -> Image.Image:
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    if not np.any(alpha > 0):
        raise ValueError("Mask alpha của ảnh bị rỗng.")
    if rgba.size == (512, 512):
        return rgba
    return resize_and_center(rgba, (512, 512), 0.94)


# Backward-compatible name for existing callers.
standardize_rgba = standardize_image


class ImageSearchService:
    def __init__(self, database_root: Path, *, backend: str = 'local') -> None:
        self.database_root = database_root
        self.hog_output_directory = (
            database_root.resolve().parent / "output" / "hog extract"
        )
        self._index: LocalSearchIndex | PostgresSearchIndex | None = None
        self._lock = Lock()
        if backend not in {'local', 'postgres'}:
            raise ValueError('Search backend must be local or postgres')
        self.backend = backend

    def _build_index(self) -> LocalSearchIndex:
        items: list[SearchItem] = []
        combined: list[np.ndarray] = []
        groups: dict[str, list[np.ndarray]] = {name: [] for name in FEATURE_ORDER}
        paths = sorted(
            (
                path
                for path in self.database_root.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=lambda path: path.as_posix().lower(),
        )
        for path in paths:
            try:
                with Image.open(path) as opened:
                    normalized = standardize_image(opened)
                result = extract_features(
                    prepare_image(np.asarray(normalized, dtype=np.uint8)),
                    metadata={"source": str(path), "label": path.parent.name},
                )
                if result.combined is None:
                    continue
                content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                items.append(SearchItem(content_hash, str(path.resolve()), path.parent.name))
                combined.append(result.combined)
                for name in FEATURE_ORDER:
                    groups[name].append(result.features[name].l2_values)
            except (OSError, ValueError):
                continue
        if len(items) < 2:
            raise ValueError("Kho ảnh không có đủ hai ảnh hợp lệ để tìm kiếm.")
        return LocalSearchIndex(
            items,
            np.stack(combined),
            {name: np.stack(values) for name, values in groups.items()},
            target_pca_dim=128,
        )

    def get_index(self) -> LocalSearchIndex | PostgresSearchIndex:
        if self._index is None:
            with self._lock:
                if self._index is None:
                    self._index = PostgresSearchIndex() if self.backend == 'postgres' else self._build_index()
        return self._index

    @staticmethod
    def _has_alpha_channel(path: str | Path) -> bool:
        try:
            with Image.open(path) as opened:
                return "A" in opened.getbands()
        except OSError:
            return False

    def search(
        self,
        source: str | Path,
        processor: Any = None,
        *,
        settings=None,
        processor_factory=None,
        metric: str = "cosine",
        top_k: int = 5,
        progress=None,
    ) -> SearchOutput:
        started = time.perf_counter()
        resolved_settings = settings if settings is not None else getattr(processor, 'settings', None)
        if resolved_settings is None:
            raise ValueError('Cần cấu hình xử lý ảnh trước khi tìm kiếm.')
        # Validate bytes, format, decodeability and size through the same
        # project contract before either alpha reuse or model inference.
        try:
            load_validated_image(source, resolved_settings)
        except ImageValidationError as exc:
            raise ValueError(str(exc)) from exc
        input_file = preserve_uploaded_input(
            source, resolved_settings.output_directory
        )
        input_ready = time.perf_counter()
        if self._has_alpha_channel(input_file):
            with Image.open(input_file) as opened:
                query_image = standardize_image(opened)
            preprocessing = "existing_alpha"
        else:
            if processor is None:
                if processor_factory is None:
                    raise ValueError('Ảnh chưa tách nền cần bộ xử lý tách nền.')
                processor = processor_factory()
            removed = processor.process(input_file)
            query_image = standardize_image(removed.output)
            preprocessing = removed.metadata["preprocessing"]

        preprocessing_ready = time.perf_counter()
        # Load the selected DB configuration before extracting the query, so its
        # weights/fingerprint and PCA projection agree with the gallery.
        index = self.get_index()
        index_ready = time.perf_counter()
        config = index.config if self.backend == 'postgres' else DEFAULT_CONFIG
        if progress is not None:
            progress(0.45, desc='Đang trích xuất 5 nhóm đặc trưng…')
        prepared = prepare_image(np.asarray(query_image, dtype=np.uint8), config=config)
        features = extract_features(prepared, config=config)
        features_ready = time.perf_counter()
        save_hog_visualization(
            prepared,
            self.hog_output_directory,
            Path(input_file).stem,
            config=config,
        )
        visualization_ready = time.perf_counter()
        if progress is not None:
            progress(0.7, desc='Đang truy vấn PostgreSQL tìm ảnh tương đồng…')
        response = index.search(features, top_k=top_k, metric=metric)
        database_ready = time.perf_counter()
        gallery = [
            (
                match["source"],
                _format_result_caption(match),
            )
            for match in response["matches"]
        ]
        details = {
            "success": True,
            "input_file": str(input_file),
            "preprocessing": preprocessing,
            "query_size": [512, 512],
            "feature_dimension": int(features.combined.size) if features.combined is not None else 0,
            "feature_groups": {
                name: {
                    "dimension": int(features.features[name].dim),
                    "normalization": "L2",
                    "valid": bool(features.features[name].valid),
                }
                for name in features.combined_order
            },
            "pca_dimension": index.pca_dimension,
            "metric": response["metric"],
            "fallback_used": response["fallback_used"],
            "top_k": len(response["matches"]),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "timings_seconds": {
                "input_validation": round(input_ready - started, 3),
                "preprocessing": round(preprocessing_ready - input_ready, 3),
                "feature_extraction": round(features_ready - index_ready, 3),
                "hog_visualization": round(visualization_ready - features_ready, 3),
                "index_initialization": round(index_ready - preprocessing_ready, 3),
                "database_query": round(database_ready - visualization_ready, 3),
            },
            "index": index.stats(),
            "matches": response["matches"],
        }
        return SearchOutput(
            query_image,
            gallery,
            json.dumps(_display_feature_names(details), ensure_ascii=False, indent=2),
            features,
            preprocessing,
        )
