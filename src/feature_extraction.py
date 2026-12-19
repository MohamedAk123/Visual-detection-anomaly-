"""Fixed HOG geometry and normalized uniform-LBP texture histogram."""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from src.preprocessing import validate_grayscale

HOG_ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)
LBP_POINTS = 8
LBP_RADIUS = 1
FEATURE_SCHEMA = "hog_9_8x8_2x2_L2-Hys+lbp_uniform_8_1_hist10"
SOBEL_SCHEMA = f"sobel3_magnitude+{FEATURE_SCHEMA}"


def extract_features(image: np.ndarray, *, sobel: bool = False) -> np.ndarray:
    """Return a finite float32 vector: HOG followed by 10 LBP bins.

    Input must be a preprocessed grayscale uint8 array, at least 16x16.
    All images in one experiment must use the same preprocessing dimensions.
    LBP is computed on integers to avoid floating-point comparison artifacts.
    With Sobel enabled, HOG uses the edge magnitude and LBP still uses the input.
    Scaling across samples is fitted by the training-only sklearn pipeline.
    """
    validate_grayscale(image)
    if min(image.shape) < 16:
        raise ValueError("HOG requires dimensions >= 16.")
    hog_image = image
    if sobel:
        dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
        hog_image = cv2.magnitude(dx, dy)
    gradient = hog(
        hog_image,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
        channel_axis=None,
    )
    texture = local_binary_pattern(image, LBP_POINTS, LBP_RADIUS, method="uniform")
    histogram, _ = np.histogram(texture, bins=np.arange(LBP_POINTS + 3))
    histogram = histogram.astype(np.float64) / image.size
    features = np.concatenate((gradient, histogram)).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite feature values detected.")
    return features
