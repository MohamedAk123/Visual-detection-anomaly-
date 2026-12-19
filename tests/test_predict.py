"""Image-level inference must reuse the saved representation and thresholds."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.dataset import build_manifest, save_manifest
from src.feature_extraction import extract_features
from src.models import load_bundle, save_bundle
from src.predict import predict_image
from src.preprocessing import PreprocessingConfig, preprocess_image
from src.train import TrainingConfig, train_from_manifest


def test_api_and_cli_use_saved_configuration(mvtec, tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifest.json"
    save_manifest(build_manifest(mvtec, "bottle"), manifest_path)
    bundle = train_from_manifest(mvtec, manifest_path, TrainingConfig(n_estimators=5), PreprocessingConfig(16, 24))
    model_path = tmp_path / "models.joblib"
    save_bundle(bundle, model_path)
    restored = load_bundle(model_path)
    image_path = mvtec / "bottle/test/crack/000.png"

    def no_fit(*args, **kwargs):
        raise AssertionError("Inference must never fit")

    for model in restored.models.values():
        monkeypatch.setattr(model.pipeline, "fit", no_fit)
    result = predict_image(restored, image_path)
    features = extract_features(preprocess_image(image_path, PreprocessingConfig(16, 24)))[None, :]
    assert result["category"] == "bottle"
    for name, model in restored.models.items():
        assert result["models"][name]["score"] == model.anomaly_scores(features).item()
        assert result["models"][name]["label"] == model.predict(features).item()
        assert result["models"][name]["threshold"] == model.threshold
    command = [sys.executable, "-m", "src.predict", "--model", str(model_path), "--image", str(image_path)]
    process = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == result
    with pytest.raises(FileNotFoundError):
        predict_image(restored, tmp_path / "missing.png")
