"""Integration checks using temporary synthetic images and a real CLI call."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.feature_extraction import extract_features
from src.pipeline import extract_directory
from src.preprocessing import preprocess_image


def test_export_provenance_and_reproducibility(tmp_path, write_image, texture):
    source = tmp_path / "images"
    b = write_image(source / "b.png", texture)
    a = write_image(source / "a.png", np.zeros_like(texture))
    first, second = tmp_path / "first.npz", tmp_path / "second.npz"
    assert extract_directory(source, first) == (2, 8110)
    extract_directory(source, second)
    with np.load(first, allow_pickle=False) as artifact, np.load(second) as repeat:
        assert artifact["paths"].tolist() == ["a.png", "b.png"]
        assert artifact["sha256"].tolist() == [
            hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b)
        ]
        np.testing.assert_array_equal(artifact["features"], repeat["features"])
        np.testing.assert_array_equal(
            artifact["features"][1], extract_features(preprocess_image(b))
        )
        metadata = json.loads(artifact["metadata"].item())
        assert metadata["preprocessing"] == {"height": 128, "width": 128}
        assert "scikit-image" in metadata["versions"]
    original = first.read_bytes()
    with pytest.raises(FileExistsError):
        extract_directory(source, first)
    assert first.read_bytes() == original


def test_empty_input(tmp_path):
    with pytest.raises(ValueError, match="No supported images"):
        extract_directory(tmp_path, tmp_path / "empty.npz")
    assert not (tmp_path / "empty.npz").exists()


def test_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_directory(tmp_path / "missing", tmp_path / "features.npz")


def test_corrupt_image_aborts_export(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"invalid")
    target = tmp_path / "features.npz"
    with pytest.raises(ValueError, match="decode"):
        extract_directory(tmp_path, target)
    assert not target.exists()


def test_output_extension(tmp_path):
    with pytest.raises(ValueError, match=".npz"):
        extract_directory(tmp_path, tmp_path / "features.npy")


def test_cli(tmp_path, write_image, texture):
    source = tmp_path / "images"
    write_image(source / "sample.png", texture)
    output = tmp_path / "result.npz"
    result = subprocess.run(
        [sys.executable, "-m", "src.pipeline", "--input-dir", str(source),
         "--output", str(output)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "1 images x 8110 features" in result.stdout
    with np.load(output, allow_pickle=False) as artifact:
        assert artifact["features"].shape == (1, 8110)
