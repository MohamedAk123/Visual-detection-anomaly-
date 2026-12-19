"""Train Isolation Forest and One-Class SVM on ResNet18 descriptors.

`resnet18` describes the whole image; `resnet18_local` describes the deviations
measured by the spatial model, so a small defect is not diluted.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from src.benchmark import write_summary
from src.dataset import load_manifest, manifest_digest
from src.evaluate import compute_metrics, save_evaluation
from src.extract_dataset import CATEGORIES
from src.local_inspection import BACKBONE_FILE, BACKBONE_SHA256, describe_deep, describe_deviation, load_local, spatial_config
from src.models import ModelBundle, environment_versions, load_bundle, save_bundle
from src.representation import DEEP_PROFILES, FeatureConfig
from src.train import TrainingConfig, fit_models


@threadpool_limits.wrap(limits=1, user_api="blas")
def run_category(category: str, root: Path, manifests: Path, models: Path, reports: Path,
                 profile: str) -> dict:
    cv2.setNumThreads(1)
    manifest = load_manifest(manifests / f"{category}_splits.json", root)
    if manifest.category != category:
        raise ValueError(f"Manifest category differs for {category}.")
    backbone = models.parent / BACKBONE_FILE

    provenance, excluded = {}, set()
    if profile == "resnet18_local":
        spatial_path = models.parent / "mvtec_spatial" / f"{category}.joblib"
        spatial = load_local(spatial_path)
        if spatial.provenance["manifest_sha256"] != manifest_digest(manifest):
            raise ValueError(f"Spatial model and manifest differ for {category}.")
        provenance["spatial_sha256"] = hashlib.sha256(spatial_path.read_bytes()).hexdigest()
        # Images stored in the bank are at distance zero from themselves: they cannot describe normality.
        excluded = set(spatial.provenance["reference_paths"])

    def vector(path):
        if profile == "resnet18_local":
            return describe_deviation(spatial.response_map(path, backbone)[0])
        return describe_deep(path, backbone, category)

    def describe(split):
        samples = [s for s in manifest.select(split) if s.path not in excluded]
        return (np.stack([vector(root / s.path) for s in samples]),
                np.array([s.label for s in samples], dtype=np.uint8))

    train, validation = describe("train"), describe("validation")
    config, features = TrainingConfig(), FeatureConfig(profile)
    bundle = ModelBundle(
        models=fit_models(*train, *validation, config, isolation_pca=profile == "resnet18"),
        preprocessing=spatial_config(category), training_config=asdict(config),
        provenance={
            "category": category, "manifest_sha256": manifest_digest(manifest), "backbone_sha256": BACKBONE_SHA256,
            "split_seed": manifest.seed, "n_train": len(train[0]), "n_validation": len(validation[0]),
            "n_features": train[0].shape[1],
            "train_paths": [s.path for s in manifest.select("train") if s.path not in excluded],
            "validation_paths": [s.path for s in manifest.select("validation")],
            **provenance,
        },
        versions=environment_versions(), feature_schema=features.schema, features=features,
    )
    path = models / f"{category}.joblib"
    save_bundle(bundle, path)
    bundle = load_bundle(path)

    vectors, labels = describe("test")
    results = {}
    for name, model in bundle.models.items():
        scores = model.anomaly_scores(vectors)
        results[name] = {"metrics": compute_metrics(labels, scores, model.threshold), "scores": scores.tolist(),
                         "predictions": (scores > model.threshold).astype(int).tolist()}
    report = {
        "schema_version": 1, "category": category, "manifest_sha256": manifest_digest(manifest),
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "training_config": bundle.training_config, "versions": bundle.versions,
        "preprocessing": asdict(bundle.preprocessing), "feature_schema": bundle.feature_schema,
        "n_train": len(train[0]), "n_validation": len(validation[0]),
        "paths": [s.path for s in manifest.select("test")], "labels": labels.tolist(), "models": results,
    }
    save_evaluation(report, reports / f"{category}_evaluation.json")
    print(category, {name: round(data["metrics"]["recall"], 3) for name, data in results.items()}, flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--manifests", type=Path, default=Path("reports/mvtec_refined"))
    parser.add_argument("--profile", choices=DEEP_PROFILES, default="resnet18_local")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    directory = "mvtec_resnet_local" if args.profile == "resnet18_local" else "mvtec_resnet"
    args.models = args.models or Path("models") / directory
    args.reports = args.reports or Path("reports") / directory
    for folder in (args.models, args.reports):
        if folder.is_dir() and any(folder.iterdir()):
            parser.error(f"Choose a new output directory: {folder} is not empty.")
        folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(run_category, category, args.data_root, args.manifests, args.models, args.reports,
                                   args.profile)
                   for category in CATEGORIES]
        write_summary([future.result() for future in futures], args.reports)


if __name__ == "__main__":
    main()
