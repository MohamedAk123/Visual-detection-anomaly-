"""Exercise split isolation and provenance without downloading real MVTec data."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from src.dataset import build_manifest, load_manifest, save_manifest


def test_splits_labels_and_mask_exclusion(mvtec):
    manifest = build_manifest(mvtec, "bottle")
    train, validation, test = (manifest.select(s) for s in ("train", "validation", "test"))
    assert [len(train), len(validation), len(test)] == [8, 2, 5]
    assert all(s.label == 0 and s.defect_type == "good" for s in train + validation)
    assert all("/train/good/" in s.path for s in train + validation)
    assert all("/test/" in s.path for s in test)
    assert sorted(s.label for s in test) == [0, 0, 1, 1, 1]
    assert all(s.label == int(s.defect_type != "good") for s in test)
    assert all("ground_truth" not in s.path for s in manifest.samples)
    for left, right in ((train, validation), (train, test), (validation, test)):
        assert {s.path for s in left}.isdisjoint(s.path for s in right)
        assert {s.pixel_sha256 for s in left}.isdisjoint(s.pixel_sha256 for s in right)
    assert {s.path for s in train + validation} == {
        p.relative_to(mvtec).as_posix() for p in (mvtec / "bottle/train/good").glob("*.png")
    }


def test_seed_reproducibility_and_test_independence(mvtec):
    first = build_manifest(mvtec, "bottle", seed=42)
    assert first == build_manifest(mvtec, "bottle", seed=42)
    other = build_manifest(mvtec, "bottle", seed=7)
    assert first.select("validation") != other.select("validation")
    assert first.select("test") == other.select("test")


def test_fraction_rounds_up(mvtec):
    assert len(build_manifest(mvtec, "bottle", 0.21).select("validation")) == 3


def test_test_content_cannot_change_training_split(mvtec, write_image):
    first = build_manifest(mvtec, "bottle")
    write_image(mvtec / "bottle/test/new_defect/new.png", np.zeros((24, 32), dtype=np.uint8))
    second = build_manifest(mvtec, "bottle")
    assert first.select("train") == second.select("train")
    assert first.select("validation") == second.select("validation")
    assert len(second.select("test")) == len(first.select("test")) + 1


def test_json_roundtrip_relocation_and_no_overwrite(mvtec, tmp_path):
    manifest = build_manifest(mvtec, "bottle")
    output = tmp_path / "splits.json"
    save_manifest(manifest, output)
    assert load_manifest(output, mvtec) == manifest
    relocated = tmp_path / "relocated"
    shutil.copytree(mvtec, relocated)
    assert load_manifest(output, relocated) == manifest
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        save_manifest(manifest, output)
    assert output.read_bytes() == original
    second = tmp_path / "repeat.json"
    save_manifest(build_manifest(mvtec, "bottle"), second)
    assert original == second.read_bytes()


@pytest.mark.parametrize("field,value", [("label", 1), ("split", "test"), ("path", "../outside.png")])
def test_reject_manipulated_records(mvtec, tmp_path, field, value):
    payload = build_manifest(mvtec, "bottle").to_dict()
    record = next(s for s in payload["samples"] if s["split"] == "train")
    record[field] = value
    output = tmp_path / "altered.json"
    output.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        load_manifest(output, mvtec)


@pytest.mark.parametrize("change", ["modify", "remove", "add"])
def test_reject_changed_dataset(mvtec, tmp_path, write_image, change):
    output = tmp_path / "splits.json"
    save_manifest(build_manifest(mvtec, "bottle"), output)
    image = mvtec / "bottle/test/crack/000.png"
    if change == "remove":
        image.unlink()
    else:
        if change == "add":
            image = image.with_name("new.png")
        write_image(image, np.zeros((24, 32, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="mismatch"):
        load_manifest(output, mvtec)


@pytest.mark.parametrize("destination", ["train/good/copy.png", "test/good/copy.png", "test/crack/copy.png"])
def test_reject_exact_duplicates(mvtec, destination):
    source = mvtec / "bottle/train/good/000.png"
    shutil.copyfile(source, mvtec / "bottle" / destination)
    with pytest.raises(ValueError, match="Duplicate images"):
        build_manifest(mvtec, "bottle")


def test_reject_reencoded_duplicate_pixels(mvtec):
    source = mvtec / "bottle/train/good/000.png"
    image = cv2.imdecode(np.frombuffer(source.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    success, encoded = cv2.imencode(".bmp", image)
    assert success
    (mvtec / "bottle/test/good/copy.bmp").write_bytes(encoded.tobytes())
    with pytest.raises(ValueError, match="Duplicate images"):
        build_manifest(mvtec, "bottle")


def test_reject_training_anomalies(mvtec, write_image):
    write_image(mvtec / "bottle/train/crack/000.png", np.zeros((24, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="train/good"):
        build_manifest(mvtec, "bottle")


def test_reject_corrupt_images(mvtec):
    (mvtec / "bottle/test/crack/000.png").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="decode"):
        build_manifest(mvtec, "bottle")


def test_reject_invalid_layout(mvtec, write_image):
    write_image(mvtec / "bottle/test/unclassified.png", np.zeros((24, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="layout"):
        build_manifest(mvtec, "bottle")


def test_requires_at_least_two_normals(mvtec):
    for path in sorted((mvtec / "bottle/train/good").glob("*.png"))[1:]:
        path.unlink()
    with pytest.raises(ValueError, match="At least two"):
        build_manifest(mvtec, "bottle")


def test_requires_test_images(mvtec):
    for path in (mvtec / "bottle/test").rglob("*.png"):
        path.unlink()
    with pytest.raises(ValueError, match="official test"):
        build_manifest(mvtec, "bottle")


def test_one_class_test_is_allowed(mvtec):
    for path in (mvtec / "bottle/test/crack").glob("*.png"):
        path.unlink()
    assert {s.label for s in build_manifest(mvtec, "bottle").select("test")} == {0}


@pytest.mark.parametrize("fraction", [0, 1, -0.1, float("nan"), float("inf"), True, "0.2"])
def test_invalid_fraction(mvtec, fraction):
    with pytest.raises(ValueError, match="fraction"):
        build_manifest(mvtec, "bottle", fraction)


def test_fraction_must_leave_training_images(mvtec):
    with pytest.raises(ValueError, match="no training images"):
        build_manifest(mvtec, "bottle", 0.99)


@pytest.mark.parametrize("category", ["", ".", "..", "../bottle", "a/b", "a\\b", "C:bottle"])
def test_invalid_category(mvtec, category):
    with pytest.raises(ValueError, match="Category"):
        build_manifest(mvtec, category)


@pytest.mark.parametrize("seed", [True, -1, 2**32, 3.5])
def test_invalid_seed(mvtec, seed):
    with pytest.raises(ValueError, match="Seed"):
        build_manifest(mvtec, "bottle", seed=seed)


def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="Category"):
        build_manifest(tmp_path, "bottle")


def test_invalid_split_name(mvtec):
    with pytest.raises(ValueError, match="Unknown split"):
        build_manifest(mvtec, "bottle").select("validation_typo")


@pytest.mark.parametrize("payload", [[], {}, {"schema_version": 999}])
def test_reject_invalid_manifest_payload(tmp_path, payload):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid split manifest"):
        load_manifest(path, tmp_path)


def test_reject_unsupported_schema(mvtec, tmp_path):
    payload = build_manifest(mvtec, "bottle").to_dict()
    payload["schema_version"] = 999
    path = tmp_path / "future.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        load_manifest(path, mvtec)


def test_cli(mvtec, tmp_path):
    output = tmp_path / "splits.json"
    command = [sys.executable, "-m", "src.dataset", "--data-root", str(mvtec),
               "--category", "bottle", "--output", str(output)]
    cwd = Path(__file__).resolve().parents[1]
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "train=8, validation=2, test=5" in result.stdout
    assert load_manifest(output, mvtec).category == "bottle"
    repeated = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert repeated.returncode == 1
    assert "Dataset preparation failed" in repeated.stderr
