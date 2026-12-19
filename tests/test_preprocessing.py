"""Verify image conventions, decoding failures and explicit size handling."""

import numpy as np
import pytest

from src.preprocessing import PreprocessingConfig, preprocess_image


def test_color_conversion_and_non_square_size(tmp_path, write_image):
    bgr = np.zeros((40, 60, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255
    path = write_image(tmp_path / "pièce.png", bgr)
    image = preprocess_image(path, PreprocessingConfig(height=24, width=32))
    assert image.shape == (24, 32)
    assert image.dtype == np.uint8
    np.testing.assert_array_equal(image, np.full((24, 32), 76, dtype=np.uint8))


def test_grayscale_identity(tmp_path, write_image, texture):
    path = write_image(tmp_path / "gray.png", texture)
    np.testing.assert_array_equal(
        preprocess_image(path, PreprocessingConfig(64, 64)), texture
    )


def test_bgra_is_supported(tmp_path, write_image):
    image = np.full((16, 16, 4), 255, dtype=np.uint8)
    result = preprocess_image(write_image(tmp_path / "rgba.png", image))
    assert np.all(result == 255)


def test_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "missing.png")


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_invalid_file(tmp_path, content):
    path = tmp_path / "broken.png"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="decode"):
        preprocess_image(path)


def test_reject_high_bit_depth(tmp_path, write_image):
    path = write_image(tmp_path / "16bit.png", np.zeros((32, 32), dtype=np.uint16))
    with pytest.raises(ValueError, match="8-bit"):
        preprocess_image(path)


@pytest.mark.parametrize("value", [0, -1, 15, 32.5, True])
def test_invalid_dimensions(value):
    with pytest.raises(ValueError):
        PreprocessingConfig(height=value)
