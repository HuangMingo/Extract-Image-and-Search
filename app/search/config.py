from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping

FEATURE_ORDER = ("hsv_global", "hsv_spatial", "lbp_spatial", "hog", "gabor_response_map")
FEATURE_DIMS = {
    "hsv_global": 288,
    "hsv_spatial": 1152,
    "lbp_spatial": 160,
    "hog": 3528,
    "gabor_response_map": 4096,
}

COMBINED_FEATURE_DIM = sum(FEATURE_DIMS.values())

# Database column names are independent of descriptor/model identifiers.
FEATURE_DB_COLUMNS = {name: ('gabor_spartial' if name == 'gabor_response_map' else name)
                      for name in FEATURE_ORDER}


@dataclass(frozen=True)
class FeatureConfig:
    """Cấu hình các bộ mô tả dùng cho tìm kiếm ảnh động vật."""

    config_version: str = "animal-face-gabor-map-v4"
    schema_version: str = "animal-feature-result-v1"
    extractor_version: str = "0.4.0"
    color_size: int = 512
    gray_size: int = 128
    size_mode: str = "strict"
    alpha_threshold: int = 0
    hsv_h_bins: int = 18
    hsv_s_bins: int = 4
    hsv_v_bins: int = 4
    achromatic_s_threshold: int = 16
    achromatic_v_threshold: int = 16
    hsv_spatial_rows: int = 2
    hsv_spatial_cols: int = 2
    lbp_points: int = 8
    lbp_radius: int = 1
    lbp_method: str = "uniform"
    lbp_rows: int = 4
    lbp_cols: int = 4
    lbp_bins: int = 10
    hog_orientations: int = 9
    hog_pixels_per_cell: tuple[int, int] = (16, 16)
    hog_cells_per_block: tuple[int, int] = (2, 2)
    hog_block_norm: str = "L2-Hys"
    hog_transform_sqrt: bool = False
    hog_gray_share: float = 0.60
    hog_mask_share: float = 0.40
    gabor_rows: int = 8
    gabor_cols: int = 8
    gabor_map_rows: int = 16
    gabor_map_cols: int = 16
    gabor_wavelengths: tuple[float, ...] = (4.0, 8.0, 16.0, 32.0)
    gabor_orientations: int = 4
    gabor_kernel_size: int = 21
    gabor_sigma_ratio: float = 0.56
    gabor_gamma: float = 0.5
    background_gray: int = 0
    l2_eps: float = 1e-12
    weights: tuple[tuple[str, float], ...] = (
        ("hsv_global", 0.02),
        ("hsv_spatial", 0.13),
        ("lbp_spatial", 0.22),
        ("hog", 0.28),
        ("gabor_response_map", 0.35),
    )

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def weight_map(self) -> Mapping[str, float]:
        return dict(self.weights)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


DEFAULT_CONFIG = FeatureConfig()

# Đổi giá trị này thành metadata.config_fingerprint trong public.animal,
# sau đó khởi động lại ứng dụng. Không cần sửa weights ở DEFAULT_CONFIG.
SEARCH_CONFIG_ID = DEFAULT_CONFIG.fingerprint


def config_from_parameters(parameters: dict) -> FeatureConfig:
    """Restore JSONB parameters without changing the fingerprint's numeric types.

    Retrieval currently supports the existing descriptors with different weights
    and version labels. Other extractor changes require a separate migration.
    """
    defaults = DEFAULT_CONFIG.as_dict()
    if not isinstance(parameters, dict) or set(parameters) != set(defaults):
        raise ValueError('parameters phải chứa đầy đủ các trường của FeatureConfig.')
    values = dict(parameters)
    for name, default in defaults.items():
        if name == 'weights':
            continue
        value = values[name]
        if isinstance(default, tuple):
            if not isinstance(value, (list, tuple)) or len(value) != len(default):
                raise ValueError(f'Tham số {name} không hợp lệ.')
            restored = []
            for item, template in zip(value, default):
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise ValueError(f'Tham số {name} không hợp lệ.')
                if not math.isfinite(item) or (isinstance(template, int) and item != int(item)):
                    raise ValueError(f'Tham số {name} không hợp lệ.')
                restored.append(type(template)(item))
            values[name] = tuple(restored)
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'Tham số {name} không hợp lệ.')
            values[name] = float(value)
        elif type(value) is not type(default):
            raise ValueError(f'Tham số {name} không hợp lệ.')

    weights = values['weights']
    if not isinstance(weights, (list, tuple)) or len(weights) != len(FEATURE_ORDER):
        raise ValueError('weights phải có đúng năm nhóm đặc trưng.')
    restored_weights = []
    for expected, pair in zip(FEATURE_ORDER, weights):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] != expected:
            raise ValueError('weights phải có đúng tên và thứ tự FEATURE_ORDER.')
        weight = pair[1]
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight < 0):
            raise ValueError('Trọng số phải là số hữu hạn, không âm.')
        restored_weights.append((expected, float(weight)))
    if not math.isclose(sum(w for _, w in restored_weights), 1.0, abs_tol=1e-9, rel_tol=0):
        raise ValueError('Tổng trọng số phải bằng 1.')
    values['weights'] = tuple(restored_weights)
    config = FeatureConfig(**values)
    for name, default in defaults.items():
        if name not in {'weights', 'config_version'} and getattr(config, name) != default:
            raise ValueError(f'Cấu hình thay đổi {name}; luồng này chỉ hỗ trợ đổi bộ trọng số.')
    return config
