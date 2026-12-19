"""Check category aggregation and resumable experiments on small fake inputs."""

import json
import shutil

import pytest

from src.benchmark import aggregate_reports, run_benchmark
from src.models import MODEL_NAMES
from src.preprocessing import PreprocessingConfig
from src.train import TrainingConfig


def test_macro_averages_do_not_weight_category_size_or_impute_missing():
    reports = []
    for category, size, auc in (("bottle", 100, 0.2), ("cable", 10, 0.8)):
        metrics = {"auroc": auc, "precision": None, "recall": 0.5, "f1": 0.4}
        reports.append({"category": category, "n_train": 8, "n_validation": 2,
                        "labels": [0] * size, "models": {name: {"metrics": dict(metrics)} for name in MODEL_NAMES}})
    reports[0]["models"]["isolation_forest"]["metrics"]["precision"] = 0.6
    summary = aggregate_reports(reports)
    assert summary["models"]["isolation_forest"]["auroc"]["macro_mean"] == 0.5
    precision = summary["models"]["isolation_forest"]["precision"]
    assert precision == {"macro_mean": 0.6, "valid_categories": 1, "total_categories": 2}
    # All-missing metrics remain unavailable.
    assert summary["models"]["one_class_svm"]["precision"]["macro_mean"] is None
    assert summary["n_test"] == 110
    with pytest.raises(ValueError):
        aggregate_reports([reports[0], reports[0]])


def test_two_category_run_resume_and_configuration_guard(mvtec, tmp_path, monkeypatch):
    import src.benchmark as module

    shutil.copytree(mvtec / "bottle", mvtec / "cable")
    reports, models = tmp_path / "reports", tmp_path / "models"
    config, preprocessing = TrainingConfig(n_estimators=5), PreprocessingConfig(16, 16)
    summary = run_benchmark(mvtec, reports, models, ("bottle", "cable"), config, preprocessing)
    assert summary["categories"] == ["bottle", "cable"]
    assert summary["n_train"] == 16
    assert summary["n_validation"] == 4
    assert summary["n_test"] == 10
    assert len(list(models.glob("*.joblib"))) == 2
    assert len((reports / "summary.csv").read_text().splitlines()) == 5
    before = {path.name: path.read_bytes() for path in models.glob("*.joblib")}

    def no_training(*args, **kwargs):
        raise AssertionError("Resume must reuse fitted models")

    monkeypatch.setattr(module, "train_from_manifest", no_training)
    repeated = run_benchmark(mvtec, reports, models, ("bottle", "cable"), config, preprocessing, resume=True)
    assert repeated == summary
    assert before == {path.name: path.read_bytes() for path in models.glob("*.joblib")}
    with pytest.raises(FileExistsError):
        run_benchmark(mvtec, reports, models, ("bottle", "cable"), config, preprocessing)
    with pytest.raises(ValueError, match="settings differ"):
        run_benchmark(mvtec, reports, models, ("bottle", "cable"), TrainingConfig(n_estimators=6), preprocessing, resume=True)
    report_path = reports / "bottle_evaluation.json"
    payload = json.loads(report_path.read_text())
    payload["models"]["isolation_forest"]["metrics"]["auroc"] = -1
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation mismatch"):
        run_benchmark(mvtec, reports, models, ("bottle", "cable"), config, preprocessing, resume=True)
