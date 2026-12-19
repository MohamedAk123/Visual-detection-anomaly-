"""Verify normal-only fitting, calibration isolation and persisted baselines."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pytest

from src.dataset import build_manifest, save_manifest
from src.models import MODEL_NAMES, ModelBundle, environment_versions, load_bundle, save_bundle
from src.preprocessing import PreprocessingConfig
from src.train import TrainingConfig, fit_models, train_from_manifest


@pytest.fixture
def matrices():
    rng = np.random.default_rng(27)
    return rng.normal(size=(40, 6)), rng.normal(loc=4, size=(20, 6))


@pytest.fixture
def fitted(matrices):
    train, validation = matrices
    return fit_models(train, np.zeros(len(train)), validation, np.zeros(len(validation)),
                      TrainingConfig(n_estimators=15, validation_fpr=0.1))


def test_scalers_fit_training_only_and_scores_have_shared_convention(matrices, fitted):
    train, validation = matrices
    assert set(fitted) == set(MODEL_NAMES)
    for model in fitted.values():
        scaler = model.pipeline.named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_, train.mean(axis=0))
        assert scaler.n_samples_seen_ == len(train)
        assert not np.allclose(scaler.mean_, np.vstack((train, validation)).mean(axis=0))
        np.testing.assert_allclose(model.anomaly_scores(validation), -model.pipeline.score_samples(validation))
        assert set(model.predict(validation)).issubset({0, 1})
        assert np.mean(model.predict(validation)) <= 0.1


def test_validation_changes_neither_fitted_estimator_nor_scaler(matrices, fitted):
    train, validation = matrices
    changed = fit_models(train, np.zeros(len(train)), validation * 100, np.zeros(len(validation)),
                         TrainingConfig(n_estimators=15, validation_fpr=0.1))
    for name in MODEL_NAMES:
        np.testing.assert_array_equal(fitted[name].anomaly_scores(train), changed[name].anomaly_scores(train))
        np.testing.assert_array_equal(
            fitted[name].pipeline.named_steps["scaler"].mean_,
            changed[name].pipeline.named_steps["scaler"].mean_,
        )


def test_score_equal_to_threshold_is_normal(matrices, fitted):
    train, _ = matrices
    for model in fitted.values():
        score = model.anomaly_scores(train[:1]).item()
        assert replace(model, threshold=score).predict(train[:1]).item() == 0
        assert replace(model, threshold=score - 1).predict(train[:1]).item() == 1


def test_reproducible_fit(matrices, fitted):
    train, validation = matrices
    repeat = fit_models(train, np.zeros(len(train)), validation, np.zeros(len(validation)),
                        TrainingConfig(n_estimators=15, validation_fpr=0.1))
    for name in MODEL_NAMES:
        np.testing.assert_array_equal(fitted[name].anomaly_scores(validation), repeat[name].anomaly_scores(validation))
        assert fitted[name].threshold == repeat[name].threshold


@pytest.mark.parametrize("target", ["train", "validation"])
def test_reject_anomalies_before_fitting(matrices, target):
    train, validation = matrices
    train_y, validation_y = np.zeros(len(train)), np.zeros(len(validation))
    (train_y if target == "train" else validation_y)[0] = 1
    with pytest.raises(ValueError, match="normal label"):
        fit_models(train, train_y, validation, validation_y)


@pytest.mark.parametrize("invalid", [np.empty((0, 6)), np.zeros(6), np.zeros((2, 0)),
    np.full((3, 6), np.nan), np.full((3, 6), np.inf), np.full((3, 6), "bad"),
    np.zeros((3, 6), dtype=complex)])
def test_reject_bad_feature_matrices(matrices, invalid):
    _, validation = matrices
    with pytest.raises(ValueError):
        fit_models(invalid, np.zeros(len(invalid)), validation, np.zeros(len(validation)))


def test_reject_bad_shapes(matrices):
    train, validation = matrices
    for x, y, v in ((train[:1], np.zeros(1), validation),
                    (train, np.zeros(len(train) - 1), validation),
                    (train, np.zeros(len(train)), validation[:, :2])):
        with pytest.raises(ValueError):
            fit_models(x, y, v, np.zeros(len(v)))


@pytest.mark.parametrize("kwargs", [
    {"seed": -1}, {"seed": True}, {"n_estimators": 0}, {"n_estimators": 1.5},
    {"svm_nu": 0}, {"svm_nu": 1.1}, {"svm_nu": float("nan")},
    {"validation_fpr": 0}, {"validation_fpr": 1}, {"validation_fpr": True},
    {"svm_gamma": "invalid"},
])
def test_invalid_training_config(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


def test_scoring_rejects_invalid_features(matrices, fitted):
    train, _ = matrices
    for model in fitted.values():
        with pytest.raises(ValueError, match="dimension"):
            model.anomaly_scores(train[:, :2])
        with pytest.raises(ValueError, match="finite"):
            model.predict(np.full_like(train, np.nan))


def test_persistence_preserves_scores_and_no_overwrite(tmp_path, matrices, fitted):
    bundle = ModelBundle(fitted, PreprocessingConfig(), {}, {}, environment_versions())
    path = tmp_path / "model.joblib"
    save_bundle(bundle, path)
    restored = load_bundle(path)
    _, validation = matrices
    for name in MODEL_NAMES:
        np.testing.assert_array_equal(fitted[name].anomaly_scores(validation), restored.models[name].anomaly_scores(validation))
        np.testing.assert_array_equal(fitted[name].predict(validation), restored.models[name].predict(validation))
    with pytest.raises(FileExistsError):
        save_bundle(bundle, path)


@pytest.mark.parametrize("change", ["environment", "schema", "features", "models", "threshold"])
def test_reject_incompatible_artifacts(tmp_path, fitted, change):
    bundle = ModelBundle(fitted, PreprocessingConfig(), {}, {}, environment_versions())
    if change == "environment":
        bundle = replace(bundle, versions={**bundle.versions, "numpy": "0.0.0"})
    elif change == "schema":
        bundle = replace(bundle, schema_version=999)
    elif change == "features":
        bundle = replace(bundle, feature_schema="unknown")
    elif change == "models":
        bundle = replace(bundle, models={})
    else:
        bundle = replace(bundle, models={name: replace(model, threshold=float("nan")) for name, model in fitted.items()})
    path = tmp_path / "incompatible.joblib"
    save_bundle(bundle, path)
    with pytest.raises(ValueError):
        load_bundle(path)


def test_reject_unrelated_artifact(tmp_path):
    path = tmp_path / "other.joblib"
    joblib.dump({"unrelated": True}, path)
    with pytest.raises(ValueError, match="schema"):
        load_bundle(path)


def test_manifest_training_never_extracts_test_features(mvtec, tmp_path, monkeypatch):
    import src.train as train_module

    manifest = build_manifest(mvtec, "bottle")
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    original = train_module.preprocess_image
    visited = []

    def guarded_preprocessing(image_path, config):
        relative = image_path.relative_to(mvtec).as_posix()
        assert "/test/" not in relative
        visited.append(relative)
        return original(image_path, config)

    monkeypatch.setattr(train_module, "preprocess_image", guarded_preprocessing)
    bundle = train_from_manifest(mvtec, path, TrainingConfig(n_estimators=10), PreprocessingConfig(16, 16))
    expected = manifest.select("train") + manifest.select("validation")
    assert set(visited) == {sample.path for sample in expected}
    assert len(visited) == len(expected)
    assert bundle.provenance["n_train"] == 8
    assert bundle.provenance["n_validation"] == 2
    assert bundle.provenance["n_features"] == 46
    assert set(bundle.provenance["train_paths"]).isdisjoint(bundle.provenance["validation_paths"])
    assert bundle.preprocessing == PreprocessingConfig(16, 16)


def test_changed_manifest_data_prevents_training(mvtec, tmp_path):
    path = tmp_path / "manifest.json"
    save_manifest(build_manifest(mvtec, "bottle"), path)
    (mvtec / "bottle/test/crack/000.png").unlink()
    with pytest.raises(ValueError, match="mismatch"):
        train_from_manifest(mvtec, path)


def test_cli_persistence_across_processes(mvtec, tmp_path):
    manifest_path = tmp_path / "splits.json"
    save_manifest(build_manifest(mvtec, "bottle"), manifest_path)
    output = tmp_path / "baseline.joblib"
    command = [sys.executable, "-m", "src.train", "--data-root", str(mvtec),
               "--manifest", str(manifest_path), "--output", str(output),
               "--height", "16", "--width", "16", "--n-estimators", "10"]
    cwd = Path(__file__).resolve().parents[1]
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Saved both models" in result.stdout
    assert set(load_bundle(output).models) == set(MODEL_NAMES)
    repeated = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert repeated.returncode == 1
    assert "already exists" in repeated.stderr
