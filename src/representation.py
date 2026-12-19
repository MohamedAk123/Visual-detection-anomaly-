"""Versioned image descriptors; old artifacts keep their original HOG/LBP path."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from src.feature_extraction import FEATURE_SCHEMA, SOBEL_SCHEMA, extract_features
from src.grid_features import GRID_EDGES_SCHEMA, GRID_SCHEMA, describe_grid
from src.preprocessing import PreprocessingConfig, preprocess_image

HYBRID_SCHEMA = "hybrid_v1_hog16_spatial_lbp_8_16_24_glcm32_rgb_moments"
DEEP_SCHEMA = "resnet18_stages123_channel_max_v1"
DEVIATION_SCHEMA = "resnet18_local_deviation_top1_3_10_30_100_median_v1"
FEATURE_SCHEMAS = {"baseline": FEATURE_SCHEMA, "hybrid": HYBRID_SCHEMA, "sobel": SOBEL_SCHEMA,
                   "grid": GRID_SCHEMA, "grid_edges": GRID_EDGES_SCHEMA,
                   "resnet18": DEEP_SCHEMA, "resnet18_local": DEVIATION_SCHEMA}
DEEP_PROFILES = ("resnet18", "resnet18_local")
GRID_PROFILES = ("grid", "grid_edges")


@dataclass(frozen=True)
class FeatureConfig:
    """A fixed profile, selected using synthetic validation rather than test data."""

    profile: str = "baseline"

    def __post_init__(self):
        if self.profile not in FEATURE_SCHEMAS:
            raise ValueError("Unknown feature profile.")

    @property
    def schema(self) -> str:
        return FEATURE_SCHEMAS[self.profile]


def read_color(path: str | Path, config: PreprocessingConfig) -> np.ndarray:
    """Read resized uint8 BGR without discarding color, with Unicode paths."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if image is None or image.dtype != np.uint8:
        raise ValueError(f"Expected a decodable 8-bit image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected grayscale, BGR or BGRA pixels.")
    interpolation = cv2.INTER_AREA if config.height <= image.shape[0] and config.width <= image.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(image, (config.width, config.height), interpolation=interpolation)


def describe_color(image: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Describe resized BGR pixels with one of two deterministic representations."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 16:
        raise ValueError("Expected a BGR uint8 image of at least 16x16.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if config.profile in GRID_PROFILES:
        return describe_grid(gray, include_edges=config.profile == "grid_edges")
    if config.profile != "hybrid":
        return extract_features(gray, sobel=config.profile == "sobel")
    # Fixed 128x128 HOG grid keeps hybrid length independent of preview size.
    gradient = hog(cv2.resize(gray, (128, 128)), orientations=9,
                   pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")
    height, width = gray.shape
    slices = [(slice(None), slice(None))] + [
        (slice(i * height // 2, (i + 1) * height // 2), slice(j * width // 2, (j + 1) * width // 2))
        for i in range(2) for j in range(2)
    ]
    lbps = [(points, local_binary_pattern(gray, points, radius, method="uniform"))
            for points, radius in ((8, 1), (16, 2), (24, 3))]
    values = [gradient]
    for rows, cols in slices:
        cell = gray[rows, cols]
        color = image[rows, cols].astype(np.float32) / 255.0
        for points, lbp in lbps:
            hist = np.bincount(lbp[rows, cols].astype(int).ravel(), minlength=points + 2)
            values.append(hist / cell.size)
        values.extend([color.mean(axis=(0, 1)), color.std(axis=(0, 1)),
                       np.quantile(color, [0.1, 0.5, 0.9], axis=(0, 1)).ravel()])
        values.append(np.quantile(cell, [0.1, 0.25, 0.5, 0.75, 0.9]) / 255.0)
    matrix = graycomatrix(gray // 8, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                         levels=32, symmetric=True, normed=True)
    values.extend(graycoprops(matrix, prop).ravel() for prop in
                  ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"))
    vector = np.concatenate(values).astype(np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Non-finite hybrid descriptors.")
    return vector


def describe_path(path: str | Path, preprocessing: PreprocessingConfig, features: FeatureConfig) -> np.ndarray:
    """Keep legacy grayscale-before-resize behaviour exactly for baseline files."""
    if features.profile in DEEP_PROFILES:
        raise ValueError("ResNet18 descriptors require the backbone and the category.")
    if features.profile == "hybrid":
        return describe_color(read_color(path, preprocessing), features)
    gray = preprocess_image(path, preprocessing)
    if features.profile in GRID_PROFILES:
        return describe_grid(gray, include_edges=features.profile == "grid_edges")
    return extract_features(gray, sobel=features.profile == "sobel")
