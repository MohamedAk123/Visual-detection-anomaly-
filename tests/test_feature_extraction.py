"""Check descriptor geometry, texture sensitivity and numerical stability."""

import numpy as np
import pytest

from src.feature_extraction import extract_features


def test_default_feature_contract():
    vector = extract_features(np.zeros((128, 128), dtype=np.uint8))
    # HOG: 15x15 blocks x 2x2 cells x 9 orientations; LBP: 10 bins.
    assert vector.shape == (8110,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    assert np.all(vector[:-10] == 0)
    assert vector[-10:].sum() == pytest.approx(1.0)


def test_texture_changes_descriptor(texture):
    vector = extract_features(texture)
    np.testing.assert_array_equal(vector, extract_features(texture.copy()))
    assert not np.allclose(vector, extract_features(texture.T.copy()))


def test_sobel_changes_hog_and_preserves_lbp():
    image = np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1))
    baseline = extract_features(image)
    filtered = extract_features(image, sobel=True)

    assert filtered.shape == baseline.shape
    assert np.isfinite(filtered).all()
    assert np.any(filtered[:-10])
    assert not np.allclose(filtered[:-10], baseline[:-10])
    np.testing.assert_array_equal(filtered[-10:], baseline[-10:])


@pytest.mark.parametrize("image", [
    np.zeros((8, 8), dtype=np.uint8),
    np.zeros((32, 32, 3), dtype=np.uint8),
    np.zeros((32, 32), dtype=np.float32),
    np.empty((0, 32), dtype=np.uint8),
])
def test_reject_invalid_arrays(image):
    with pytest.raises(ValueError):
        extract_features(image)


def test_reject_non_array():
    with pytest.raises(TypeError):
        extract_features([[0]])
