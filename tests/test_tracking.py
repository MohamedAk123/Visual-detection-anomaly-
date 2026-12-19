"""Run actual MLflow locally: persisted metrics, artifacts and idempotent export."""

import os

from src.benchmark import run_benchmark
from src.preprocessing import PreprocessingConfig
from src.tracking import log_benchmark, tracking_uri
from src.train import TrainingConfig


def test_local_mlflow_records_actual_metrics_and_reuses_exports(mvtec, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient

    reports, models, store = tmp_path / "reports", tmp_path / "models", tmp_path / "store"
    summary = run_benchmark(mvtec, reports, models, ("bottle",), TrainingConfig(n_estimators=5), PreprocessingConfig(16, 16))
    export = log_benchmark(reports, models, "Integration test", store)
    repeated = log_benchmark(reports, models, "Integration test", store)
    assert repeated["reused"]
    assert repeated["parent_run_id"] == export["parent_run_id"]
    client = MlflowClient(tracking_uri=tracking_uri(store))
    runs = client.search_runs([export["experiment_id"]])
    assert len(runs) == 3
    assert all(run.info.status == "FINISHED" for run in runs)
    for run in runs:
        if run.data.tags["kind"] == "model":
            name = run.data.tags["model"]
            assert run.data.metrics["test_auroc"] == summary["models"][name]["auroc"]["macro_mean"]
            assert run.data.params["n_train"] == "8"
            assert run.data.params["calibration_fpr_target"] == "0.05"
            assert any(key.startswith("estimator_") for key in run.data.params)
            assert client.list_artifacts(run.info.run_id, "model")[0].path.endswith("bottle.joblib")
