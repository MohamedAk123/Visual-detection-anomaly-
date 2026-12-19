"""Shared image-level inference for the CLI and FastAPI web boundary."""

import argparse
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path

from src.local_inspection import BACKBONE_FILE, describe_deep, describe_deviation, load_local
from src.models import ModelBundle, load_bundle
from src.representation import describe_path


@lru_cache(maxsize=4)
def _spatial_model(path: Path, modified: int):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return load_local(path), digest


def predict_image(bundle: ModelBundle, image_path: str | Path, backbone: str | Path | None = None) -> dict:
    """Apply the saved preprocessing and thresholds; never fit or recalibrate.

    Select the artifact for the image's known category. Scores are not anomaly
    probabilities, and this API does not infer the category or localize defects.
    """
    backbone = Path(backbone or Path("models") / BACKBONE_FILE)
    if bundle.features.profile == "resnet18_local":
        path = backbone.parent / "mvtec_spatial" / f"{bundle.provenance['category']}.joblib"
        spatial, digest = _spatial_model(path, path.stat().st_mtime_ns)
        if digest != bundle.provenance["spatial_sha256"]:
            raise ValueError("The local model changed since these models were trained.")
        features = describe_deviation(spatial.response_map(Path(image_path), backbone)[0])[None, :]
    elif bundle.features.profile == "resnet18":
        features = describe_deep(Path(image_path), backbone, bundle.provenance["category"])[None, :]
    else:
        features = describe_path(image_path, bundle.preprocessing, bundle.features)[None, :]
    models = {}
    for name, model in bundle.models.items():
        score = model.anomaly_scores(features).item()
        label = int(score > model.threshold)
        models[name] = {"score": score, "threshold": model.threshold,
                        "label": label, "decision": "anomaly" if label else "normal"}
    return {"category": bundle.provenance["category"], "models": models}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = predict_image(load_bundle(args.model), args.image)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Prediction failed: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
