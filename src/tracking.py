"""Local, idempotent MLflow export of measured reports and their model artifacts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def tracking_uri(root: str | Path = PROJECT_ROOT) -> str:
    return "sqlite:///" + (Path(root).resolve() / "mlflow.db").as_posix()


def log_benchmark(report_dir: str | Path, model_dir: str | Path,
                  experiment_name: str = "Visual Anomaly Detection",
                  store_root: str | Path = PROJECT_ROOT) -> dict:
    """Log one parent and two model runs per category, reusing completed exports.

    SQLite and artifacts stay local. All metrics come from saved reports; missing
    values are omitted. Threshold, selected settings and source hashes are logged.
    """
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param
    from src.models import load_bundle

    report_dir, model_dir, store_root = Path(report_dir), Path(model_dir), Path(store_root).resolve()
    store_root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=tracking_uri(store_root))
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        experiment_name, artifact_location=(store_root / "mlartifacts").as_uri()
    )
    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    reports = [json.loads((report_dir / f"{category}_evaluation.json").read_text(encoding="utf-8"))
               for category in summary["categories"]]
    key = hashlib.sha256(json.dumps(reports, sort_keys=True).encode()).hexdigest()
    existing = client.search_runs([experiment_id], filter_string=f"tags.export_key = '{key}' and tags.kind = 'benchmark'")
    for run in existing:
        if run.info.status == "FINISHED":
            return {"parent_run_id": run.info.run_id, "experiment_id": experiment_id,
                    "tracking_uri": tracking_uri(store_root), "reused": True}
    parent = client.create_run(experiment_id, tags={
        "mlflow.runName": report_dir.name, "export_key": key, "kind": "benchmark",
        "test_previously_exposed": "true", "evaluation_level": "image",
    }).info.run_id
    children = []
    try:
        now = int(time.time() * 1000)
        parent_metrics = [Metric(f"macro_{name}_{metric}", value["macro_mean"], now, 0)
                          for name, values in summary["models"].items() for metric, value in values.items()
                          if value["macro_mean"] is not None]
        client.log_batch(parent, metrics=parent_metrics, params=[Param(key, str(summary[key]))
                         for key in ("n_train", "n_validation", "n_test")])
        for filename in ("summary.json", "summary.csv", "summary.md", "run.json", "comparison.png", "comparison.md"):
            path = report_dir / filename
            if path.is_file():
                client.log_artifact(parent, str(path), "reports")
        for path in sorted((PROJECT_ROOT / "src").glob("*.py")):
            client.log_artifact(parent, str(path), "source")
        for filename in ("requirements.txt", "requirements-lock.txt"):
            client.log_artifact(parent, str(PROJECT_ROOT / filename), "environment")
        for report in reports:
            category = report["category"]
            model_path = model_dir / f"{category}.joblib"
            bundle = load_bundle(model_path)
            if hashlib.sha256(model_path.read_bytes()).hexdigest() != report.get("artifact_sha256"):
                raise ValueError(f"Model/report fingerprint mismatch for {category}.")
            selection_path = report_dir / f"{category}_selection.json"
            selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else None
            for name, data in report["models"].items():
                child = client.create_run(experiment_id, tags={
                    "mlflow.runName": f"{category} / {name}", "mlflow.parentRunId": parent,
                    "category": category, "model": name, "profile": bundle.features.profile,
                    "kind": "model", "test_previously_exposed": "true", "export_key": key,
                }).info.run_id
                children.append(child)
                metrics = {f"test_{metric}": value for metric, value in data["metrics"].items()
                           if metric in ("auroc", "precision", "recall", "f1") and value is not None}
                if selection:
                    metrics["synthetic_validation_auroc"] = selection["selected_models"][name]["synthetic_validation_auroc"]
                metrics["threshold"] = data["metrics"]["threshold"]
                params = {"category": category, "model": name, "feature_schema": bundle.feature_schema,
                          "height": bundle.preprocessing.height, "width": bundle.preprocessing.width,
                          "n_train": report["n_train"], "n_validation": report["n_validation"],
                          "n_test": len(report["labels"]), "manifest_sha256": report["manifest_sha256"],
                          "artifact_sha256": report["artifact_sha256"],
                          "training_config": json.dumps(bundle.training_config, sort_keys=True),
                          **{f"version_{key}": value for key, value in bundle.versions.items()}}
                policy = bundle.training_config.get("optimization_policy", bundle.training_config)
                params["calibration_fpr_target"] = policy["validation_fpr"]
                for count in ("n_selection", "n_calibration"):
                    if count in bundle.provenance:
                        params[count] = bundle.provenance[count]
                if "selected_params" in bundle.training_config:
                    estimator_params = bundle.training_config["selected_params"][name]
                elif name == "isolation_forest":
                    estimator_params = {"n_estimators": bundle.training_config["n_estimators"],
                                        "max_features": 1.0, "random_state": bundle.training_config["seed"]}
                else:
                    estimator_params = {"nu": bundle.training_config["svm_nu"],
                                        "gamma": bundle.training_config["svm_gamma"], "kernel": "rbf"}
                params.update({f"estimator_{key}": value for key, value in estimator_params.items()})
                client.log_batch(child, metrics=[Metric(key, float(value), now, 0) for key, value in metrics.items()],
                                 params=[Param(key, str(value)) for key, value in params.items()])
                for path, folder in ((model_path, "model"), (report_dir / f"{category}_evaluation.json", "evaluation"),
                                     (report_dir / f"{category}_splits.json", "data")):
                    client.log_artifact(child, str(path), folder)
                if selection_path.exists():
                    client.log_artifact(child, str(selection_path), "selection")
                client.set_terminated(child, "FINISHED")
        client.set_terminated(parent, "FINISHED")
    except Exception:
        for run_id in [parent, *children]:
            if client.get_run(run_id).info.status == "RUNNING":
                client.set_terminated(run_id, "FAILED")
        raise
    result = {"parent_run_id": parent, "model_run_ids": children, "experiment_id": experiment_id,
              "tracking_uri": tracking_uri(store_root), "reused": False}
    (report_dir / "mlflow_runs.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--experiment-name", default="Visual Anomaly Detection")
    args = parser.parse_args()
    print(json.dumps(log_benchmark(args.report_dir, args.model_dir, args.experiment_name), indent=2))


if __name__ == "__main__":
    main()
