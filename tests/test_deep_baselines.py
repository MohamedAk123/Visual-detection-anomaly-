"""Deep image descriptors feed the classical models without changing their contract."""

from pathlib import Path

import numpy as np
import pytest

from src import local_inspection, predict
from src.models import ModelBundle, environment_versions
from src.preprocessing import PreprocessingConfig
from src.representation import FeatureConfig, describe_path
from src.train import fit_models


def test_descriptor_keeps_a_small_response_and_ignores_the_background(monkeypatch):
    field = np.zeros((10, 10, 2), np.float32)
    field[4, 4, 0] = 5
    field[0, 0, 1] = 9
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:8] = True
    monkeypatch.setattr(local_inspection, "spatial_features", lambda *_: (field, mask, None))
    assert local_inspection.describe_deep(Path("x"), Path("y"), "pill").tolist() == [5, 0]


def test_prediction_uses_the_deep_descriptor_and_saved_thresholds(monkeypatch):
    rng = np.random.default_rng(0)
    train, validation = rng.normal(size=(60, 8)), rng.normal(size=(20, 8))
    models = fit_models(train, np.zeros(60), validation, np.zeros(20), isolation_pca=True)
    features = FeatureConfig("resnet18")
    bundle = ModelBundle(models, PreprocessingConfig(), {}, {"category": "bottle"}, environment_versions(),
                         features.schema, features=features)
    for value, expected in ((np.zeros(8), 0), (np.full(8, 12.0), 1)):
        monkeypatch.setattr(predict, "describe_deep", lambda *_, v=value: v)
        result = predict.predict_image(bundle, "image.png", "weights.onnx")["models"]
        assert {data["label"] for data in result.values()} == {expected}
    with pytest.raises(ValueError, match="backbone"):
        describe_path("image.png", PreprocessingConfig(), features)


def test_deviation_descriptor_grows_with_a_single_atypical_region():
    field = np.ones((40, 40), np.float32)
    normal = local_inspection.describe_deviation(field)
    field[3, 3] = 4
    small_defect = local_inspection.describe_deviation(field)
    assert normal.shape == (6,) and np.allclose(normal, 0)
    assert small_defect[0] > small_defect[1] > small_defect[2] > 0 and small_defect[-1] == 0
    with pytest.raises(ValueError, match="empty"):
        local_inspection.describe_deviation(np.zeros((4, 4)))


def test_local_descriptor_rejects_a_replaced_spatial_model(tmp_path, monkeypatch):
    (tmp_path / "mvtec_spatial").mkdir()
    (tmp_path / "mvtec_spatial/bottle.joblib").write_bytes(b"new")
    monkeypatch.setattr(predict, "load_local", lambda _: None)
    features = FeatureConfig("resnet18_local")
    bundle = ModelBundle({}, PreprocessingConfig(), {}, {"category": "bottle", "spatial_sha256": "old"},
                         environment_versions(), features.schema, features=features)
    with pytest.raises(ValueError, match="changed"):
        predict.predict_image(bundle, "image.png", tmp_path / "weights.onnx")
