"""Regression checks for position-sensitive, normal-only inspection."""

from hashlib import sha256
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import joblib
import numpy as np
import pytest

from src import local_benchmark, local_inspection
from src.api import create_app
from src.benchmark import write_summary
from src.dataset import build_manifest
from src.evaluate import compute_metrics
from src.extract_dataset import CATEGORIES
from src.local_inspection import BACKBONE_FILE, LOCAL_MODEL, SpatialInspection, anomaly_boxes, spatial_config


def test_switching_input_sizes_keeps_separate_dnn_buffers(tmp_path, monkeypatch):
    # Model the shape-dependent state of an OpenCV Net without requiring the ONNX weights.
    class Network:
        def setInput(self, data):
            self.shape = getattr(self, "shape", data.shape[-2:])

        def forward(self, layers):
            return self.shape

    path = tmp_path / BACKBONE_FILE
    path.write_bytes(b"test weights")
    monkeypatch.setattr(local_inspection, "BACKBONE_SHA256", sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: Network())
    for shape in [(256, 640), (320, 320), (256, 640), (256, 256), (320, 320)]:
        assert local_inspection._feature_maps(np.zeros((*shape, 3), np.uint8), path) == shape


def test_screw_rotation_and_background_mask():
    image = np.full((256, 256, 3), 210, np.uint8)
    cv2.rectangle(image, (30, 92), (60, 164), (60, 60, 60), -1)
    cv2.rectangle(image, (60, 118), (226, 138), (60, 60, 60), -1)
    cv2.circle(image, (95, 88), 3, (0, 0, 0), -1)
    for turns in range(4):
        aligned, mask, _ = local_inspection._align_screw(np.rot90(image, turns), spatial_config("screw"))
        assert aligned.shape == (256, 640, 3)
        assert mask.shape == (32, 80)
        assert mask[16, 40] and not mask[2, 40]
        assert mask[:, :20].sum() > mask[:, -20:].sum()


def test_boxes_are_bounded_and_keep_distinct_peak_locations():
    field = np.ones((20, 40), np.float32)
    assert not anomaly_boxes(field, None, 1, 1.5)
    assert not anomaly_boxes(np.zeros_like(field), None, 1, 1.5, require_region=True)
    field[7:10, 28:30] = 4
    field[0:2, 0:2] = 3.8
    field[16, 16] = 1.3
    first, edge = anomaly_boxes(field, None, 1, 1.5)
    assert first["x"] < .725 < first["x"] + first["width"]
    assert first["y"] < .425 < first["y"] + first["height"]
    assert edge["x"] == edge["y"] == 0
    for box in (first, edge):
        assert 0 < box["width"] <= 4 / 40 and 0 < box["height"] <= 5 / 20


def test_strong_defect_does_not_hide_a_weaker_one():
    field = np.ones((40, 40), np.float32)
    field[5:8, 5:8] = 10
    field[30:33, 30:33] = 2.5
    boxes = anomaly_boxes(field, None, 1, 2)
    assert len(boxes) == 2
    assert boxes[1]["x"] < 31.5 / 40 < boxes[1]["x"] + boxes[1]["width"]


def test_normal_variation_is_only_framed_for_an_image_in_alert():
    field = np.ones((40, 40), np.float32)
    field[20, 20] = 1.6
    assert not anomaly_boxes(field, None, 1, 2)
    assert len(anomaly_boxes(field, None, 1, 2, require_region=True)) == 1


@pytest.mark.parametrize("angle", [0, 39, 90, 185, 270])
def test_box_follows_screw_head_in_original_photo(angle):
    image = np.full((768, 768, 3), 225, np.uint8)
    cv2.rectangle(image, (84, 288), (160, 480), (45, 45, 45), -1)
    cv2.rectangle(image, (160, 350), (684, 418), (45, 45, 45), -1)
    turn = cv2.getRotationMatrix2D((384, 384), angle, 1)
    rotated = cv2.warpAffine(image, turn, (768, 768), borderMode=cv2.BORDER_REPLICATE)
    _, _, affine = local_inspection._align_screw(rotated, spatial_config("screw"))
    field = np.ones((32, 80), np.float32)
    field[14:18, 7:11] = 3
    box, = anomaly_boxes(field, affine, 1, 2)
    x, y = (turn @ [124, 384, 1]) / 768
    assert box["x"] < x < box["x"] + box["width"]
    assert box["y"] < y < box["y"] + box["height"]
    assert box["width"] < .15 and box["height"] < .15


def test_training_rejects_calibration_overlap(mvtec):
    train = build_manifest(mvtec, "bottle").select("train")
    with pytest.raises(ValueError, match="distinct"):
        local_benchmark.train_spatial("bottle", train, train[:2], mvtec, Path("unused"), "digest")


def test_spatial_web_inspection_uses_pixels_and_the_saved_threshold(tmp_path, monkeypatch):
    directory = tmp_path / "models/mvtec_spatial"
    reports = tmp_path / "reports/mvtec_spatial"
    directory.mkdir(parents=True)
    reports.mkdir(parents=True)
    (directory.parent / BACKBONE_FILE).touch()
    metrics = compute_metrics(np.array([0, 1]), np.array([0.0, 1.0]), 0.5)
    summaries = []
    for category in CATEGORIES:
        model = SpatialInspection(category, np.zeros((1, 1)), np.ones((4, 4)),
                                  0.5, 0.2, 1.0, {"n_train": 2, "n_validation": 1, "n_features": 1}, {})
        joblib.dump(model, directory / f"{category}.joblib")
        summaries.append({"category": category, "n_train": 2, "n_validation": 1, "labels": [0, 1],
                          "models": {LOCAL_MODEL: {"metrics": metrics}}})
    write_summary(summaries, reports)

    def features(path, backbone, category):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        return image[:, :, None].astype(float) / 100, None, None

    monkeypatch.setattr(local_inspection, "spatial_features", features)
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/catalog").json()["collections"][0]["id"] == "local"
    assert client.get("/api/models/local/screw").json()["width"] == 640
    assert client.get("/api/results/local").json()["summary"]["n_test"] == 2 * len(CATEGORIES)
    for intensity, filename, expected in [(50, "defect.png", 0), (51, "good.png", 1)]:
        payload = cv2.imencode(".png", np.full((4, 4), intensity, np.uint8))[1].tobytes()
        response = client.post("/api/predict", data={"collection": "local", "category": "screw"},
                               files={"image": (filename, payload, "image/png")})
        assert response.status_code == 200
        assert response.json()["models"][LOCAL_MODEL]["label"] == expected
        assert not response.json().get("localization", {}).get("boxes")

    # One distinctive region in a file named "good" still produces a model frame.
    patch = np.full((4, 4), 20, np.uint8)
    patch[:2, 2:] = 200
    payload = cv2.imencode(".png", patch)[1].tobytes()
    result = client.post("/api/predict", data={"collection": "local", "category": "screw"},
                         files={"image": ("good.png", payload, "image/png")}).json()
    assert result["localization"]["above_threshold"]
    # Classical models are optional references, never a condition for the local decision.
    assert result["references"] is None and set(result["models"]) == {LOCAL_MODEL}
    box, = result["localization"]["boxes"]
    assert box["x"] > 0 and box["y"] == 0 and box["height"] < 1
