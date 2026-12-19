"""Read images with OpenCV and apply deterministic, sample-wise transforms.

The public array convention is grayscale uint8, shape (height, width).
No statistics are estimated from a dataset.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class PreprocessingConfig:
    """Target dimensions in (height, width) order; no denoising by default."""

    height: int = 128
    width: int = 128

    def __post_init__(self) -> None:
        for value in (self.height, self.width):
            if type(value) is not int or value < 16:
                raise ValueError("Image dimensions must be integers >= 16.")


def validate_grayscale(image: np.ndarray) -> None:
    """Reject unsupported arrays instead of silently changing their range."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Expected a NumPy array.")
    if image.ndim != 2 or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Expected a nonempty 2D grayscale uint8 image.")


def preprocess_image(
    path: str | Path, config: PreprocessingConfig | None = None
) -> np.ndarray:
    """Decode an 8-bit image, convert BGR/BGRA to gray, then resize.

    Unicode paths are supported using fromfile/imdecode. Resizing stretches
    the image to the configured aspect ratio; color information is discarded.
    High-bit-depth inputs are rejected to avoid implicit range truncation.
    """
    config = config or PreprocessingConfig()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    if image.dtype != np.uint8:
        raise ValueError(f"Only 8-bit images are supported: {path}")
    if image.ndim == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    validate_grayscale(image)
    height, width = image.shape
    interpolation = (
        cv2.INTER_AREA
        if config.height <= height and config.width <= width
        else cv2.INTER_LINEAR
    )
    return cv2.resize(image, (config.width, config.height), interpolation=interpolation)
