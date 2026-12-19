"""Synthetic image fixtures: no MVTec download is needed for unit tests."""

import cv2
import numpy as np
import pytest


@pytest.fixture
def write_image():
    """Write a PNG through imencode to support Windows Unicode paths."""
    def write(path, image):
        success, encoded = cv2.imencode(".png", image)
        assert success
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded.tobytes())
        return path
    return write


@pytest.fixture
def texture():
    """Deterministic high-contrast stripes with a known orientation."""
    return np.tile(((np.arange(64) // 4) % 2 * 255).astype(np.uint8), (64, 1))


@pytest.fixture
def mvtec(tmp_path, write_image):
    """Small MVTec-shaped fixture; content has no real defect semantics."""
    root = tmp_path / "mvtec"
    rng = np.random.default_rng(2026)
    for folder, count in (("train/good", 10), ("test/good", 2), ("test/crack", 3)):
        for index in range(count):
            write_image(
                root / "bottle" / folder / f"{index:03d}.png",
                rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8),
            )
    masks = root / "bottle/ground_truth/crack"
    masks.mkdir(parents=True)
    (masks / "000_mask.png").write_bytes(b"not an input image")
    return root
