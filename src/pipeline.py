"""Extract an explicitly selected image folder into a reproducible NPZ artifact.

This module does not discover train/test splits or infer labels. Use one input
folder per split and category. The NPZ includes input-relative paths, hashes,
configuration and dependency versions, and can be opened with allow_pickle=False.
"""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from src.preprocessing import IMAGE_SUFFIXES, PreprocessingConfig
from src.representation import FeatureConfig, describe_path


def extract_directory(
    input_dir: str | Path,
    output_path: str | Path,
    config: PreprocessingConfig | None = None,
    *,
    features: FeatureConfig | None = None,
) -> tuple[int, int]:
    """Save features and provenance; refuse empty inputs and overwriting files.

    Files are processed in sorted relative-path order. Any unreadable image
    aborts extraction. This small baseline holds all features in memory.
    """
    config = config or PreprocessingConfig()
    features = features or FeatureConfig()
    input_dir, output_path = Path(input_dir), Path(output_path)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if output_path.suffix.lower() != ".npz":
        raise ValueError("Output must have a .npz extension.")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    paths = sorted(
        (p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.relative_to(input_dir).as_posix(),
    )
    if not paths:
        raise ValueError(f"No supported images found in: {input_dir}")
    matrix = np.stack([describe_path(path, config, features) for path in paths])
    metadata = {
        "schema_version": 1,
        "preprocessing": asdict(config),
        "features": features.schema,
        "versions": {name: version(name) for name in (
            "numpy", "opencv-python-headless", "scikit-image"
        )},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as stream:
        np.savez_compressed(
            stream,
            features=matrix,
            paths=np.asarray([p.relative_to(input_dir).as_posix() for p in paths]),
            sha256=np.asarray([hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]),
            metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
    return matrix.shape


def main() -> None:
    """CLI entry point; no dataset download or model training is performed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--profile", choices=("baseline", "sobel"), default="baseline")
    args = parser.parse_args()
    try:
        shape = extract_directory(
            args.input_dir, args.output, PreprocessingConfig(args.height, args.width),
            features=FeatureConfig(args.profile),
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Extraction failed: {exc}\n")
    print(f"Saved {shape[0]} images x {shape[1]} features to {args.output}")


if __name__ == "__main__":
    main()
