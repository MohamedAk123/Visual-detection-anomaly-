"""Normal-only selection using synthetic validation defects, never test labels.

    Selection normals and calibration normals are disjoint original images.
    Synthetic scores are a proxy, not a claim about real industrial defects.
"""

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.dataset import load_manifest, manifest_digest
from src.models import CalibratedModel, ModelBundle, environment_versions
from src.preprocessing import PreprocessingConfig, preprocess_image
from src.representation import FeatureConfig, describe_color, describe_path, read_color

SELECTION_POLICY = {
    "version": 1, "profiles": ["baseline", "hybrid"],
    "isolation_forest_max_features": [0.5, 1.0],
    "svm_nu": [0.05, 0.15], "svm_gamma": ["scale", 0.001],
    "synthetic_defects": ["scratch", "brightness_patch", "copy_patch"],
    "objective": "mean_best_synthetic_auroc_across_two_models",
    "validation_partition": "seeded_half_selection_half_calibration",
    "validation_fpr": 0.1, "n_estimators": 200,
}


def synthetic_defects(image: np.ndarray, seed: int) -> tuple[np.ndarray, ...]:
    """Three deterministic local perturbations, never written into raw data."""
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    height, width = max(3, h // 5), max(3, w // 5)
    top, left = int(rng.integers(0, h - height)), int(rng.integers(0, w - width))
    scratch = image.copy()
    cv2.line(scratch, (left, top), (min(w - 1, left + 2 * width), min(h - 1, top + height)),
             (255, 255, 255), max(1, h // 64))
    brightness = image.copy()
    patch = brightness[top:top + height, left:left + width].astype(np.int16)
    brightness[top:top + height, left:left + width] = np.clip(patch + 65, 0, 255).astype(np.uint8)
    copied = image.copy()
    source = image[h // 2:h // 2 + height, w // 2:w // 2 + width]
    copied[top:top + height, left:left + width] = np.flip(source, axis=1)
    return scratch, brightness, copied


def validation_partition(samples: tuple, seed: int) -> tuple[tuple, tuple]:
    """Partition by source image, before generating any synthetic descendants."""
    if len(samples) < 4:
        raise ValueError("Optimization requires at least four validation normals.")
    order = np.random.default_rng(seed).permutation(len(samples))
    count = len(samples) // 2
    return tuple(samples[i] for i in order[:count]), tuple(samples[i] for i in order[count:])


def optimize_from_manifest(data_root: str | Path, manifest_path: str | Path,
                           preprocessing: PreprocessingConfig | None = None,
                           seed: int = 42) -> tuple[ModelBundle, dict]:
    """Select shared representation and per-model settings using synthetic AUROC.

    Training fits use only manifest.train. No test image is described here.
    Normal calibration images are unused during representation/model selection.
    Thresholds are frozen on calibration only, after selection is complete.
    """
    preprocessing = preprocessing or PreprocessingConfig()
    root = Path(data_root)
    manifest = load_manifest(manifest_path, root)
    train = manifest.select("train")
    selection, calibration = validation_partition(manifest.select("validation"), seed)
    if any(s.label != 0 for s in train + selection + calibration):
        raise ValueError("Training, selection and calibration require normal images only.")
    labels = np.concatenate([np.zeros(len(selection)), np.ones(3 * len(selection))])
    trials, finalists = [], []
    for profile in SELECTION_POLICY["profiles"]:
        feature_config = FeatureConfig(profile)
        x_train = np.stack([describe_path(root / s.path, preprocessing, feature_config) for s in train])
        x_normal = np.stack([describe_path(root / s.path, preprocessing, feature_config) for s in selection])
        synthetic = []
        for index, sample in enumerate(selection):
            if profile == "baseline":
                gray = preprocess_image(root / sample.path, preprocessing)
                color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                color = read_color(root / sample.path, preprocessing)
            synthetic.extend(describe_color(image, feature_config)
                             for image in synthetic_defects(color, seed + index))
        x_selection = np.vstack([x_normal, np.stack(synthetic)])
        candidates = []
        for max_features in SELECTION_POLICY["isolation_forest_max_features"]:
            params = {"n_estimators": SELECTION_POLICY["n_estimators"], "max_features": max_features,
                      "random_state": seed, "n_jobs": 1, "contamination": "auto"}
            candidates.append(("isolation_forest", params, IsolationForest(**params)))
        for nu in SELECTION_POLICY["svm_nu"]:
            for gamma in SELECTION_POLICY["svm_gamma"]:
                params = {"kernel": "rbf", "nu": nu, "gamma": gamma}
                candidates.append(("one_class_svm", params, OneClassSVM(**params)))
        best = {}
        for name, params, estimator in candidates:
            pipeline = Pipeline([("scaler", StandardScaler()), ("estimator", estimator)])
            pipeline.fit(x_train)
            scores = CalibratedModel(pipeline, 0).anomaly_scores(x_selection)
            auc = float(roc_auc_score(labels, scores))
            row = {"profile": profile, "model": name, "params": params, "synthetic_validation_auroc": auc}
            trials.append(row)
            # Strict comparison gives deterministic preference to earlier settings on ties.
            if name not in best or auc > best[name][0]:
                best[name] = (auc, pipeline, row)
        objective = float(np.mean([entry[0] for entry in best.values()]))
        finalists.append((objective, feature_config, best))
    _, features, selected = max(finalists, key=lambda entry: entry[0])
    x_calibration = np.stack([describe_path(root / s.path, preprocessing, features) for s in calibration])
    models = {}
    for name, (_, pipeline, _) in selected.items():
        scores = CalibratedModel(pipeline, 0).anomaly_scores(x_calibration)
        threshold = float(np.quantile(scores, 1 - SELECTION_POLICY["validation_fpr"], method="higher"))
        models[name] = CalibratedModel(pipeline, threshold)
    selection_report = {
        "category": manifest.category, "policy": SELECTION_POLICY, "seed": seed,
        "selection_paths": [s.path for s in selection],
        "calibration_paths": [s.path for s in calibration], "trials": trials,
        "selected_profile": features.profile,
        "selected_models": {name: entry[2] for name, entry in selected.items()},
        "limitation": "Synthetic validation is a proxy. Official test was previously exposed by baseline evaluation.",
    }
    bundle = ModelBundle(
        models, preprocessing,
        {"optimization_policy": SELECTION_POLICY, "seed": seed,
         "selected_params": {name: entry[2]["params"] for name, entry in selected.items()}},
        {"category": manifest.category, "manifest_sha256": manifest_digest(manifest),
         "train_paths": [s.path for s in train], "validation_paths": [s.path for s in manifest.select("validation")],
         "selection_paths": [s.path for s in selection], "calibration_paths": [s.path for s in calibration],
         "n_train": len(train), "n_validation": len(selection) + len(calibration),
         "n_selection": len(selection), "n_calibration": len(calibration),
         "n_features": x_calibration.shape[1],
         "threshold_method": "independent_normal_calibration_quantile_higher_strict_gt",
         "test_previously_exposed": True},
        environment_versions(), feature_schema=features.schema, features=features,
    )
    return bundle, selection_report
