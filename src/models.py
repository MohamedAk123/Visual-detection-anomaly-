"""Calibrated anomaly models and versioned persistence shared by later APIs."""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
import platform

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src.feature_extraction import FEATURE_SCHEMA
from src.preprocessing import PreprocessingConfig
from src.representation import FeatureConfig

MODEL_NAMES = ("isolation_forest", "one_class_svm")


def environment_versions() -> dict[str, str]:
    """Capture dependencies affecting preprocessing, fitting and persistence."""
    return {"python": platform.python_version(), **{
        name: version(name) for name in (
            "numpy", "scipy", "scikit-learn", "scikit-image",
            "opencv-python-headless", "joblib",
        )
    }}


def feature_matrix(values: np.ndarray, name: str = "features") -> np.ndarray:
    """Validate a nonempty finite numeric matrix without mutating its source."""
    matrix = np.asarray(values)
    if matrix.ndim != 2 or 0 in matrix.shape or matrix.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a nonempty 2D numeric matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain finite values only.")
    return matrix


@dataclass(frozen=True)
class CalibratedModel:
    """A fitted sklearn pipeline plus a validation-derived anomaly threshold."""

    pipeline: Pipeline
    threshold: float

    def anomaly_scores(self, features: np.ndarray) -> np.ndarray:
        """Higher means more anomalous; scores are not probabilities."""
        matrix = feature_matrix(features)
        if matrix.shape[1] != self.pipeline.n_features_in_:
            raise ValueError("Feature dimension does not match the trained model.")
        scores = -np.asarray(self.pipeline.score_samples(matrix), dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("Estimator returned non-finite anomaly scores.")
        return scores

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Use the frozen threshold: normal=0, anomaly=1, strictly score > threshold."""
        return (self.anomaly_scores(features) > self.threshold).astype(np.uint8)


@dataclass(frozen=True)
class ModelBundle:
    """The two baselines trained on one split, with preprocessing and provenance."""

    models: dict[str, CalibratedModel]
    preprocessing: PreprocessingConfig
    training_config: dict
    provenance: dict
    versions: dict[str, str]
    feature_schema: str = FEATURE_SCHEMA
    schema_version: int = 1
    features: FeatureConfig = FeatureConfig()


def save_bundle(bundle: ModelBundle, path: str | Path) -> None:
    """Save both fitted models in one compressed artifact; never overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        joblib.dump(bundle, stream, compress=3)


def load_bundle(path: str | Path) -> ModelBundle:
    """Load a trusted local joblib artifact and reject incompatible environments.

    Joblib uses pickle: never load an artifact from an untrusted source.
    Version checking happens after deserialization; it is a compatibility check.
    """
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle) or bundle.schema_version != 1:
        raise ValueError("Unsupported model artifact schema.")
    if bundle.feature_schema != bundle.features.schema or set(bundle.models) != set(MODEL_NAMES):
        raise ValueError("Unsupported feature schema or model set.")
    if bundle.versions != environment_versions():
        raise ValueError("Model environment differs; use the recorded Python and dependency versions.")
    if any(not np.isfinite(model.threshold) for model in bundle.models.values()):
        raise ValueError("Model artifact contains a non-finite threshold.")
    return bundle
