"""Check feature sensitivity and source-level isolation in proxy selection."""

import cv2
import numpy as np
import pytest

from src.dataset import build_manifest, save_manifest
from src.models import load_bundle, save_bundle
from src.optimization import optimize_from_manifest, synthetic_defects, validation_partition
from src.preprocessing import PreprocessingConfig
from src.representation import FeatureConfig, describe_color


def test_hybrid_preserves_color_and_local_texture_information():
    blue = np.zeros((64, 64, 3), np.uint8)
    blue[:, :, 0] = 255
    red = np.zeros_like(blue)
    red[:, :, 2] = 255
    config = FeatureConfig("hybrid")
    a, b = describe_color(blue, config), describe_color(red, config)
    assert a.dtype == np.float32
    assert np.isfinite(a).all()
    assert a.shape == b.shape
    assert not np.allclose(a, b)
    assert describe_color(blue, FeatureConfig()).shape == (1774,)
    np.testing.assert_array_equal(a, describe_color(blue.copy(), config))


def test_synthetic_descendants_are_deterministic_and_do_not_mutate_source():
    source = np.random.default_rng(3).integers(0, 200, (32, 32, 3), dtype=np.uint8)
    original = source.copy()
    first, second = synthetic_defects(source, 42), synthetic_defects(source, 42)
    assert len(first) == 3
    np.testing.assert_array_equal(source, original)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, source)
        assert not np.shares_memory(a, source)


def test_partition_requires_enough_normals():
    with pytest.raises(ValueError):
        validation_partition((1, 2, 3), 42)


@pytest.fixture
def small_policy(monkeypatch):
    import src.optimization as module
    monkeypatch.setitem(module.SELECTION_POLICY, "n_estimators", 5)
    monkeypatch.setitem(module.SELECTION_POLICY, "svm_nu", [0.05])
    monkeypatch.setitem(module.SELECTION_POLICY, "svm_gamma", ["scale"])
    return module


def test_optimization_excludes_test_and_keeps_calibration_independent(mvtec, tmp_path, monkeypatch, small_policy, write_image):
    module = small_policy
    manifest = build_manifest(mvtec, "bottle", validation_fraction=0.4)
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    for name in ("describe_path", "read_color", "preprocess_image"):
        original = getattr(module, name)

        def guard(image_path, *args, _original=original, **kwargs):
            assert "/test/" not in image_path.as_posix()
            return _original(image_path, *args, **kwargs)

        monkeypatch.setattr(module, name, guard)
    config = PreprocessingConfig(32, 32)
    bundle, report = optimize_from_manifest(mvtec, path, config)
    train = set(bundle.provenance["train_paths"])
    selection, calibration = set(report["selection_paths"]), set(report["calibration_paths"])
    assert train.isdisjoint(selection | calibration)
    assert selection.isdisjoint(calibration)
    assert selection | calibration == {s.path for s in manifest.select("validation")}
    assert len(report["trials"]) == 6
    for model in bundle.models.values():
        assert model.pipeline.named_steps["scaler"].n_samples_seen_ == 6
    model_path = tmp_path / "selected.joblib"
    save_bundle(bundle, model_path)
    assert load_bundle(model_path).features == bundle.features
    # Changing calibration pixels must not change the trials or selected settings.
    selected_calibration = sorted(calibration)[0]
    write_image(mvtec / selected_calibration, np.full((24, 32, 3), 17, np.uint8))
    revised_path = tmp_path / "revised.json"
    save_manifest(build_manifest(mvtec, "bottle", validation_fraction=0.4), revised_path)
    revised, revised_report = optimize_from_manifest(mvtec, revised_path, config)
    assert revised_report["trials"] == report["trials"]
    assert revised_report["selected_models"] == report["selected_models"]
    assert revised.features == bundle.features
