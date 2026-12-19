"""Check metrics against hand-computable examples and frozen model behaviour."""

from dataclasses import replace

import numpy as np
import pytest

from src.dataset import build_manifest, save_manifest
from src.evaluate import compute_metrics, evaluate_bundle, save_evaluation
from src.preprocessing import PreprocessingConfig
from src.train import TrainingConfig, train_from_manifest


def test_known_confusion_and_auc():
    result = compute_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
    assert result["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert result["auroc"] == 0.75
    assert result["precision"] == result["recall"] == result["f1"] == 0.5


def test_ranking_and_threshold_are_distinct():
    labels, scores = [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
    result = compute_metrics(labels, scores, 2.0)
    assert result["auroc"] == 1.0
    assert result["precision"] is None
    assert result["recall"] == result["f1"] == 0
    assert "precision" in result["unavailable_reasons"]


def test_single_class_and_equal_threshold():
    result = compute_metrics([0, 0], [0.1, 0.2], 0.2)
    assert result["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 0}
    for metric in ("auroc", "precision", "recall", "f1"):
        assert result[metric] is None
        assert metric in result["unavailable_reasons"]
    assert compute_metrics([1], [1.0], 0.5)["recall"] == 1


@pytest.mark.parametrize("labels,scores,threshold", [
    ([], [], 0), ([0, 2], [0, 1], 0), ([0], [float("nan")], 0),
    ([0], [0], float("inf")), ([0, 1], [0], 0), ([[0]], [[0]], 0),
])
def test_reject_invalid_metric_inputs(labels, scores, threshold):
    with pytest.raises(ValueError):
        compute_metrics(labels, scores, threshold)


def test_evaluation_uses_test_only_and_never_refits(mvtec, tmp_path, monkeypatch):
    import src.evaluate as module

    path = tmp_path / "splits.json"
    manifest = build_manifest(mvtec, "bottle")
    save_manifest(manifest, path)
    bundle = train_from_manifest(mvtec, path, TrainingConfig(n_estimators=5), PreprocessingConfig(16, 16))
    original = module.preprocess_image
    visited = []

    def guarded(image_path, config):
        visited.append(image_path.relative_to(mvtec).as_posix())
        assert "/test/" in visited[-1]
        return original(image_path, config)

    def no_fit(*args, **kwargs):
        raise AssertionError("Evaluation must not refit anything")

    monkeypatch.setattr(module, "preprocess_image", guarded)
    for model in bundle.models.values():
        monkeypatch.setattr(model.pipeline, "fit", no_fit)
    thresholds = {name: model.threshold for name, model in bundle.models.items()}
    report = evaluate_bundle(bundle, mvtec, path)
    assert visited == [s.path for s in manifest.select("test")]
    assert report["labels"] == [s.label for s in manifest.select("test")]
    for name, result in report["models"].items():
        assert result["metrics"]["threshold"] == thresholds[name]
        assert len(result["scores"]) == len(result["predictions"]) == 5
    output = tmp_path / "evaluation.json"
    save_evaluation(report, output)
    with pytest.raises(FileExistsError):
        save_evaluation(report, output)
    wrong = replace(bundle, provenance={**bundle.provenance, "manifest_sha256": "wrong"})
    with pytest.raises(ValueError, match="do not match"):
        evaluate_bundle(wrong, mvtec, path)
