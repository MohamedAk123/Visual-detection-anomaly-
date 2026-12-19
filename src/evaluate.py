"""Image-level held-out evaluation with frozen, validation-calibrated thresholds."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.dataset import load_manifest, manifest_digest
from src.feature_extraction import extract_features
from src.models import ModelBundle, load_bundle
from src.preprocessing import preprocess_image
from src.representation import describe_path


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Compute binary metrics, representing undefined quantities with JSON null.

    No threshold is selected here. A single-class test has no AUROC; precision
    is undefined with no positive predictions, recall with no positive labels.
    F1 is undefined only when 2TP+FP+FN=0. Record each missing metric's reason.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 1 or not len(labels) or labels.shape != scores.shape:
        raise ValueError("Labels and scores must be matching nonempty 1D arrays.")
    if labels.dtype.kind not in "biuf" or not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary (normal=0, anomaly=1).")
    if scores.dtype.kind not in "fiu" or not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Scores and threshold must be finite numeric values.")
    predictions = (scores > threshold).astype(np.uint8)
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    missing = {}
    metrics = {}
    if len(np.unique(labels)) == 2:
        metrics["auroc"] = float(roc_auc_score(labels, scores))
    else:
        metrics["auroc"] = None
        missing["auroc"] = "Test labels contain only one class."
    for name, numerator, denominator, reason in (
        ("precision", tp, tp + fp, "No predicted anomalies."),
        ("recall", tp, tp + fn, "No labelled anomalies."),
        ("f1", 2 * tp, 2 * tp + fp + fn, "No labelled or predicted anomalies."),
    ):
        metrics[name] = numerator / denominator if denominator else None
        if not denominator:
            missing[name] = reason
    return {
        **metrics, "unavailable_reasons": missing,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n_test": len(labels), "n_normal": int(np.sum(labels == 0)),
        "n_anomaly": int(np.sum(labels == 1)), "threshold": float(threshold),
    }


def evaluate_bundle(bundle: ModelBundle, data_root: str | Path, manifest_path: str | Path) -> dict:
    """Verify training provenance, then score the official test without refitting."""
    manifest = load_manifest(manifest_path, data_root)
    if (bundle.provenance.get("manifest_sha256") != manifest_digest(manifest)
            or bundle.provenance.get("category") != manifest.category):
        raise ValueError("Model and evaluation manifest do not match.")
    samples = manifest.select("test")
    features = np.stack([
        (extract_features(preprocess_image(Path(data_root) / sample.path, bundle.preprocessing))
         if bundle.features.profile == "baseline" else
         describe_path(Path(data_root) / sample.path, bundle.preprocessing, bundle.features))
        for sample in samples
    ])
    labels = np.asarray([sample.label for sample in samples], dtype=np.uint8)
    results = {}
    for name, model in bundle.models.items():
        scores = model.anomaly_scores(features)
        results[name] = {
            "metrics": compute_metrics(labels, scores, model.threshold),
            "scores": scores.tolist(),
            "predictions": (scores > model.threshold).astype(int).tolist(),
        }
    return {
        "schema_version": 1, "category": manifest.category,
        "manifest_sha256": manifest_digest(manifest),
        "training_config": bundle.training_config, "versions": bundle.versions,
        "preprocessing": asdict(bundle.preprocessing), "feature_schema": bundle.feature_schema,
        "n_train": bundle.provenance["n_train"], "n_validation": bundle.provenance["n_validation"],
        "paths": [sample.path for sample in samples], "labels": labels.tolist(),
        "models": results,
    }


def save_evaluation(report: dict, path: str | Path) -> None:
    """Persist per-image scores and metrics without replacing an earlier report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        report = evaluate_bundle(load_bundle(args.model), args.data_root, args.manifest)
        save_evaluation(report, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    for name, result in report["models"].items():
        print(name, json.dumps(result["metrics"], allow_nan=False))


if __name__ == "__main__":
    main()
