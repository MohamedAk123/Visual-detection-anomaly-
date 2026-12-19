"""Train the local comparison detector on normal samples, then evaluate MVTec AD."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from src.benchmark import write_summary
from src.dataset import load_manifest, manifest_digest
from src.evaluate import compute_metrics, save_evaluation
from src.extract_dataset import CATEGORIES
from src.local_inspection import (
    BACKBONE_FILE, BACKBONE_SHA256, LOCAL_MODEL, LOCAL_SCHEMA, MAX_REFERENCE_PATCHES, SPATIAL_SCHEMA,
    LocalInspection, SpatialInspection, _image_score, distances, embeddings, load_local, patch_distances, project_response,
    spatial_features,
)
from src.models import environment_versions


VALIDATION_FPR = 0.10
SPATIAL_FPR = 0.05
SPATIAL_REFERENCES = 150
SPATIAL_BANK = 4096
SPATIAL_POOL = 40000
SEED = 42


def train_local(category, train, validation, root: Path, backbone: Path, digest: str) -> LocalInspection:
    if len(train) < 2 or not validation or any(sample.label != 0 for sample in (*train, *validation)):
        raise ValueError("Local inspection requires separate normal training and validation samples.")
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(train))
    scale_count = max(1, len(train) // 5)
    reference = [train[index] for index in order[scale_count:]]
    scale_samples = [train[index] for index in order[:scale_count]]
    patches_per_image = max(1, -(-MAX_REFERENCE_PATCHES // len(reference)))
    patch_samples, whole_images = [], []
    for sample in reference:
        patches, whole = embeddings(root / sample.path, backbone)
        indices = rng.choice(len(patches), min(patches_per_image, len(patches)), replace=False)
        patch_samples.append(patches[indices])
        whole_images.append(whole)
    all_patches = np.vstack(patch_samples)
    bank = all_patches[rng.choice(len(all_patches), min(len(all_patches), MAX_REFERENCE_PATCHES), replace=False)]
    global_bank = np.stack(whole_images)

    def measure(samples):
        return np.stack([distances(embeddings(root / sample.path, backbone), bank, global_bank) for sample in samples])

    scales = np.maximum(np.median(measure(scale_samples), axis=0), 1e-6)
    validation_scores = (measure(validation) / scales).max(axis=1)
    threshold = float(np.quantile(validation_scores, 1 - VALIDATION_FPR, method="higher"))
    provenance = {
        "manifest_sha256": digest, "backbone_sha256": BACKBONE_SHA256,
        "seed": SEED, "validation_fpr": VALIDATION_FPR,
        "n_train": len(train), "n_validation": len(validation), "n_features": bank.shape[1],
        "reference_paths": [sample.path for sample in reference],
        "scale_paths": [sample.path for sample in scale_samples],
        "calibration_paths": [sample.path for sample in validation],
    }
    return LocalInspection(category, bank, global_bank, scales, threshold, provenance, environment_versions())


def select_references(patches: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Greedy farthest-point sampling: rare normal patterns stay represented."""
    projected = patches @ rng.standard_normal((patches.shape[1], 32), dtype=np.float32)
    norms = np.sum(projected * projected, axis=1)
    closest = np.full(len(patches), np.inf, dtype=np.float32)
    chosen, index = [], int(rng.integers(len(patches)))
    for _ in range(min(count, len(patches))):
        chosen.append(index)
        closest = np.minimum(closest, norms + norms[index] - 2 * projected @ projected[index])
        closest[chosen] = -1
        index = int(closest.argmax())
    return patches[chosen]


def train_spatial(category, train, validation, root, backbone, digest):
    """Keep representative normal patches, then calibrate alert and region levels on held-out normals."""
    if (len(train) < 2 or not validation or any(s.label != 0 for s in (*train, *validation))
            or {s.path for s in train} & {s.path for s in validation}):
        raise ValueError("Expected distinct normal training and calibration images.")
    rng = np.random.default_rng(SEED)
    samples = [train[i] for i in rng.permutation(len(train))[:SPATIAL_REFERENCES]]
    # Separate images measure the usual distance: a reference is at distance zero from itself.
    scale_count = max(1, len(samples) // 6)
    scale_samples, reference = samples[:scale_count], samples[scale_count:]
    per_image = -(-SPATIAL_POOL // len(reference))
    pool = []
    for sample in reference:
        features, mask, _ = spatial_features(root / sample.path, backbone, category)
        patches = features[mask] if mask is not None else features.reshape(-1, features.shape[-1])
        pool.append(patches[rng.choice(len(patches), min(per_image, len(patches)), replace=False)])
    bank = select_references(np.concatenate(pool), SPATIAL_BANK, rng)
    normal_maps = np.stack([patch_distances(spatial_features(root / s.path, backbone, category)[0], bank)
                            for s in scale_samples])
    typical = cv2.GaussianBlur(np.median(normal_maps, axis=0), (5, 5), 1)
    typical = np.maximum(0.7 * typical + 0.3 * np.median(typical), 1e-6)
    provenance = {
        "manifest_sha256": digest, "backbone_sha256": BACKBONE_SHA256, "seed": SEED,
        "validation_fpr": SPATIAL_FPR, "n_features": bank.shape[1],
        "n_train": len(samples), "n_validation": len(validation),
        "reference_paths": [s.path for s in reference], "scale_paths": [s.path for s in scale_samples],
        "calibration_paths": [s.path for s in validation],
    }
    model = SpatialInspection(category, bank, typical, 0.0, 0.0, 0.0, provenance, environment_versions())
    scores, peaks, levels = [], [], []
    for sample in validation:
        field, affine = model.response_map(root / sample.path, backbone)
        response = project_response(field, affine)
        scores.append(_image_score(field))
        peaks.append(response.max())
        levels.append(np.median(response[response > 0]))
    return replace(model, threshold=float(np.quantile(scores, 1 - SPATIAL_FPR, method="higher")),
                   baseline=float(np.median(levels)), region_threshold=float(np.quantile(peaks, 1 - SPATIAL_FPR)))


@threadpool_limits.wrap(limits=1, user_api="blas")
def run_category(category, root, manifests, models, reports, spatial=False):
    cv2.setNumThreads(1)
    print(f"{category}: preparing normal reference images", flush=True)
    manifest = load_manifest(manifests / f"{category}_splits.json", root)
    if manifest.category != category:
        raise ValueError(f"Manifest category differs for {category}.")
    digest = manifest_digest(manifest)
    model_path = models / f"{category}.joblib"
    report_path = reports / f"{category}_evaluation.json"
    backbone = models.parent / BACKBONE_FILE
    if model_path.is_file():
        model = load_local(model_path)
        if (model.category != category or model.schema != (SPATIAL_SCHEMA if spatial else LOCAL_SCHEMA)
                or model.provenance["manifest_sha256"] != digest
                or model.provenance["backbone_sha256"] != BACKBONE_SHA256
                or model.versions != environment_versions()):
            raise ValueError(f"Existing local model does not match the run for {category}.")
    else:
        fit = train_spatial if spatial else train_local
        model = fit(category, manifest.select("train"), manifest.select("validation"), root, backbone, digest)
        with NamedTemporaryFile(dir=models, delete=False) as temporary:
            tmp_path = Path(temporary.name)
        try:
            joblib.dump(model, tmp_path, compress=3)
            tmp_path.rename(model_path)
        finally:
            tmp_path.unlink(missing_ok=True)
    with model_path.open("rb") as stream:
        artifact_hash = file_digest(stream, "sha256").hexdigest()
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["artifact_sha256"] != artifact_hash:
            raise ValueError(f"Report does not match the local artifact for {category}.")
        return report

    samples = manifest.select("test")
    scores = np.array([model.score_image(root / sample.path, backbone) for sample in samples])
    labels = np.array([sample.label for sample in samples])
    metrics = compute_metrics(labels, scores, model.threshold)
    report = {
        "schema_version": 1, "category": category, "feature_schema": model.schema,
        "manifest_sha256": digest, "artifact_sha256": artifact_hash, "versions": model.versions,
        "preprocessing": asdict(model.image_config), "training_config": {"validation_fpr": model.provenance["validation_fpr"]},
        "n_train": model.provenance["n_train"], "n_validation": model.provenance["n_validation"],
        "paths": [sample.path for sample in samples], "labels": labels.tolist(),
        "models": {LOCAL_MODEL: {"metrics": metrics, "scores": scores.tolist(),
                                 "predictions": (scores > model.threshold).astype(int).tolist()}},
    }
    save_evaluation(report, report_path)
    print(f"{category}: {metrics['confusion_matrix']} AUROC={metrics['auroc']:.3f}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--manifests", type=Path, default=Path("reports/mvtec_refined"))
    parser.add_argument("--spatial", action="store_true", help="Use the higher-resolution spatial detector.")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    directory = "mvtec_spatial" if args.spatial else "mvtec_local"
    args.models = args.models or Path("models") / directory
    args.reports = args.reports or Path("reports") / directory
    if args.workers < 1 or len(set(args.categories)) != len(args.categories):
        parser.error("Choose unique categories and at least one worker.")
    args.models.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(args.categories))) as executor:
        futures = [executor.submit(run_category, category, args.data_root, args.manifests, args.models, args.reports, args.spatial)
                   for category in args.categories]
        write_summary([future.result() for future in futures], args.reports)


if __name__ == "__main__":
    main()
