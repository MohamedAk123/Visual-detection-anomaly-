"""HTTP contracts, real inference, result provenance and invalid inputs."""

import json
import shutil

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.api import create_app
from src.benchmark import write_summary
from src.dataset import build_manifest, save_manifest
from src.evaluate import evaluate_bundle
from src.models import save_bundle
from src.preprocessing import PreprocessingConfig
from src.train import TrainingConfig, train_from_manifest


@pytest.fixture
def service(mvtec, tmp_path):
    root = tmp_path / "service"
    data = root / "data/raw/mvtec_ad"
    shutil.copytree(mvtec, data)
    manifest = root / "reports/mvtec_baseline/bottle_splits.json"
    save_manifest(build_manifest(data, "bottle"), manifest)
    bundle = train_from_manifest(data, manifest, TrainingConfig(n_estimators=5), PreprocessingConfig(16, 16))
    save_bundle(bundle, root / "models/mvtec_baseline/bottle.joblib")
    report = evaluate_bundle(bundle, data, manifest)
    write_summary([report], manifest.parent)
    return TestClient(create_app(root)), root, data, report


def test_health_and_empty_catalog(tmp_path):
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/catalog").json()["total_models"] == 0


def test_catalog_details_and_results_are_measured(service):
    client, root, data, report = service
    catalog = client.get("/api/catalog").json()
    assert catalog["total_models"] == 2
    assert catalog["collections"][0]["categories"] == ["bottle"]
    details = client.get("/api/models/baseline/bottle").json()
    assert details["counts"]["n_train"] == 8
    assert details["height"] == 16
    assert details["models"]["one_class_svm"]["parameters"]["nu"] == 0.05
    result = client.get("/api/results/baseline").json()
    assert len(result["rows"]) == 2
    assert result["summary"]["n_test"] == len(report["labels"])
    for row in result["rows"]:
        assert row["auroc"] == report["models"][row["model"]]["metrics"]["auroc"]


def test_examples_and_inference_match_saved_report(service):
    client, root, data, report = service
    examples = client.get("/api/examples/bottle").json()["images"]
    assert examples and examples[0]["defect_type"] == "good"
    example = examples[0]
    image = client.get(example["url"])
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    result = client.post("/api/predict", data={"collection": "baseline", "category": "bottle"},
                         files={"image": ("image.png", image.content, "image/png")})
    assert result.status_code == 200, result.text
    result = result.json()
    index = report["paths"].index(f"bottle/test/{example['id']}")
    for name, model in result["models"].items():
        assert model["score"] == report["models"][name]["scores"][index]
        assert model["label"] == report["models"][name]["predictions"][index]
    assert result["latency_ms"] >= 0
    assert not list((root / "models").glob("*.png"))


@pytest.mark.parametrize("payload,status", [(b"", 400), (b"invalid image", 400), (b"0" * (10 * 1024 * 1024 + 1), 413)], ids=["empty", "corrupt", "oversize"])
def test_reject_invalid_images(service, payload, status):
    client, *_ = service
    result = client.post("/api/predict", data={"collection": "baseline", "category": "bottle"},
                         files={"image": ("bad.png", payload, "image/png")})
    assert result.status_code == status


@pytest.mark.parametrize("url", ["/api/models/unknown/bottle", "/api/models/baseline/unknown", "/api/results/refined", "/api/image/bottle/good/missing.png", "/api/examples/unknown"])
def test_unknown_resources_are_not_exposed(service, url):
    client, *_ = service
    assert client.get(url).status_code == 404


def test_no_paths_outside_dataset_are_served(service):
    client, root, *_ = service
    (root / "secret.png").write_bytes(b"secret")
    assert client.get("/api/image/bottle/%2e%2e%2f%2e%2e%2f%2e%2e%2f%2e%2e/secret.png").status_code == 404


def test_reference_is_separate_from_inference(service, write_image):
    client, _, data, _ = service
    gallery = client.get("/api/examples/bottle").json()["images"]
    assert gallery[0]["annotation_url"] is None
    sample = next(item for item in gallery if item["id"] == "crack/000.png")
    url = sample["annotation_url"]
    assert client.get(url).status_code == 404  # unreadable fixture
    photo = client.get(sample["url"]).content

    def inspect():
        response = client.post("/api/predict", data={"collection": "baseline", "category": "bottle"},
                               files={"image": ("upload.png", photo, "image/png")})
        assert response.status_code == 200
        return response.json()

    result = inspect()
    mask = np.zeros((24, 32), np.uint8)
    mask[9:14, 24:32] = 255
    write_image(data / "bottle/ground_truth/crack/000_mask.png", mask)
    annotation = client.get(url).json()
    assert (annotation["width"], annotation["height"]) == (32, 24)
    assert sorted(annotation["contours"][0]) == [[24, 9], [24, 13], [31, 9], [31, 13]]
    assert inspect()["models"] == result["models"]
    assert "contours" not in result
    assert client.get("/api/annotation/bottle/good/000.png").status_code == 404
    assert client.get("/api/annotation/bottle/crack/999.png").status_code == 404


def test_tiff_preview_matches_decoded_pixels(service):
    client, *_ = service
    source = np.zeros((56, 125, 3), dtype=np.uint8)
    source[35:43, 100:] = (172, 10, 215)
    payload = cv2.imencode(".tiff", source)[1].tobytes()
    result = client.post("/api/preview", files={"image": ("sample.tiff", payload, "image/tiff")})
    assert result.headers["content-type"] == "image/png"
    np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(result.content, np.uint8), -1), source)
    assert client.post("/api/preview", files={"image": ("bad.tiff", b"invalid")}).status_code == 400
