"""Fit normal-only baselines and calibrate their thresholds on normal validation.

load_manifest verifies test integrity; test features are never extracted here.
"""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.dataset import SplitManifest, load_manifest, manifest_digest
from src.feature_extraction import extract_features
from src.models import CalibratedModel, ModelBundle, environment_versions, feature_matrix, save_bundle
from src.preprocessing import PreprocessingConfig, preprocess_image
from src.representation import GRID_PROFILES, FeatureConfig, describe_path


TRAINING_PROFILES = ("baseline", "sobel", *GRID_PROFILES)


@dataclass(frozen=True)
class TrainingConfig:
    """Fixed settings, never selected using official test performance.

    validation_fpr is a nominal calibration target, not a deployment guarantee.
    svm_nu controls the estimator; it is not the final alert threshold.
    """

    seed: int = 42
    n_estimators: int = 200
    svm_nu: float = 0.05
    svm_gamma: str = "scale"
    validation_fpr: float = 0.05

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an integer in [0, 2**32).")
        if type(self.n_estimators) is not int or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer.")
        for name, upper_inclusive in (("svm_nu", True), ("validation_fpr", False)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError(f"Invalid {name}.")
            valid = 0 < value <= 1 if upper_inclusive else 0 < value < 1
            if not valid:
                raise ValueError(f"Invalid {name}.")
        if self.svm_gamma not in ("scale", "auto"):
            raise ValueError("svm_gamma must be 'scale' or 'auto'.")


def _normal_labels(labels: np.ndarray, count: int, name: str) -> None:
    labels = np.asarray(labels)
    if labels.shape != (count,) or labels.dtype.kind not in "biuf" or not np.all(labels == 0):
        raise ValueError(f"{name} must contain exactly one normal label (0) per image.")


def fit_models(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    config: TrainingConfig | None = None,
    *,
    isolation_pca: bool = False,
) -> dict[str, CalibratedModel]:
    """Fit on train only; set each threshold using a normal-validation quantile.

    Both models receive the same matrices, with independent fitted scalers.
    Use the upper empirical quantile and strictly > for anomaly decisions.
    With few validation normals, thresholds may equal the maximum score.
    `isolation_pca` whitens correlated deep features, which axis-aligned trees cannot separate.
    """
    config = config or TrainingConfig()
    train = feature_matrix(train_features, "train_features")
    validation = feature_matrix(validation_features, "validation_features")
    if train.shape[0] < 2 or train.shape[1] != validation.shape[1]:
        raise ValueError("Require >=2 training rows and matching train/validation feature dimensions.")
    _normal_labels(train_labels, len(train), "train_labels")
    _normal_labels(validation_labels, len(validation), "validation_labels")
    estimators = {
        "isolation_forest": IsolationForest(
            n_estimators=config.n_estimators, random_state=config.seed,
            contamination="auto", n_jobs=1,
        ),
        "one_class_svm": OneClassSVM(kernel="rbf", nu=config.svm_nu, gamma=config.svm_gamma),
    }
    models = {}
    for name, estimator in estimators.items():
        steps = [("scaler", StandardScaler()), ("estimator", estimator)]
        if isolation_pca and name == "isolation_forest":
            steps.insert(1, ("pca", PCA(0.95, whiten=True, svd_solver="full")))
        pipeline = Pipeline(steps)
        pipeline.fit(train)
        scores = CalibratedModel(pipeline, 0.0).anomaly_scores(validation)
        threshold = float(np.quantile(scores, 1 - config.validation_fpr, method="higher"))
        models[name] = CalibratedModel(pipeline, threshold)
    return models


def _split_features(
    manifest: SplitManifest, root: Path, split: str, preprocessing: PreprocessingConfig,
    features: FeatureConfig,
) -> tuple[np.ndarray, np.ndarray]:
    samples = manifest.select(split)
    matrix = np.stack([
        (extract_features(preprocess_image(root / sample.path, preprocessing), sobel=features.profile == "sobel")
         if features.profile not in GRID_PROFILES else describe_path(root / sample.path, preprocessing, features))
        for sample in samples
    ])
    return matrix, np.asarray([sample.label for sample in samples], dtype=np.uint8)


def train_from_manifest(
    data_root: str | Path,
    manifest_path: str | Path,
    config: TrainingConfig | None = None,
    preprocessing: PreprocessingConfig | None = None,
    *,
    features: FeatureConfig | None = None,
) -> ModelBundle:
    """Verify the saved dataset and train both models without test features."""
    config, preprocessing = config or TrainingConfig(), preprocessing or PreprocessingConfig()
    features = features or FeatureConfig()
    if features.profile not in TRAINING_PROFILES:
        raise ValueError("Select a supported training profile.")
    root = Path(data_root)
    manifest = load_manifest(manifest_path, root)
    train, train_labels = _split_features(manifest, root, "train", preprocessing, features)
    validation, validation_labels = _split_features(manifest, root, "validation", preprocessing, features)
    models = fit_models(train, train_labels, validation, validation_labels, config)
    return ModelBundle(
        models=models, preprocessing=preprocessing, training_config=asdict(config),
        provenance={
            "category": manifest.category,
            "manifest_sha256": manifest_digest(manifest),
            "split_seed": manifest.seed,
            "validation_fraction": manifest.validation_fraction,
            "train_paths": [sample.path for sample in manifest.select("train")],
            "validation_paths": [sample.path for sample in manifest.select("validation")],
            "n_train": len(train), "n_validation": len(validation),
            "n_features": train.shape[1],
            "threshold_method": "validation_normal_quantile_higher_strict_gt",
            "score_convention": "higher_is_more_anomalous; normal=0; anomaly=1",
        },
        versions=environment_versions(),
        feature_schema=features.schema, features=features,
    )


def main() -> None:
    """Train and persist both baselines with a single command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--svm-nu", type=float, default=0.05)
    parser.add_argument("--svm-gamma", choices=("scale", "auto"), default="scale")
    parser.add_argument("--validation-fpr", type=float, default=0.05)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--profile", choices=TRAINING_PROFILES, default="baseline")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        config = TrainingConfig(args.seed, args.n_estimators, args.svm_nu, args.svm_gamma, args.validation_fpr)
        bundle = train_from_manifest(
            args.data_root, args.manifest, config, PreprocessingConfig(args.height, args.width),
            features=FeatureConfig(args.profile),
        )
        save_bundle(bundle, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")
    print(f"Saved both models to {args.output}")
    print(f"Training normals: {bundle.provenance['n_train']}; validation normals: {bundle.provenance['n_validation']}")
    print("Thresholds (not performance metrics):")
    for name, model in bundle.models.items():
        print(f"  {name}: {model.threshold:.8g}")


if __name__ == "__main__":
    main()
