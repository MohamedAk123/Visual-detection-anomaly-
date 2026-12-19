"""Index one MVTec AD category and freeze leakage-checked image splits.

Only train/good is split. Official test images keep their membership and labels.
No image augmentation, feature extraction, fitting or metric computation occurs.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np

from src.preprocessing import IMAGE_SUFFIXES

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class ImageSample:
    """One source image, with paths relative to the dataset root."""

    path: str
    split: str
    label: int
    defect_type: str
    sha256: str
    pixel_sha256: str


@dataclass(frozen=True)
class SplitManifest:
    """Immutable split definition. Persist it before model development."""

    category: str
    seed: int
    validation_fraction: float
    samples: tuple[ImageSample, ...]

    def select(self, split: str) -> tuple[ImageSample, ...]:
        """Return ordered records for a split; reject misspelled split names."""
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        return tuple(sample for sample in self.samples if sample.split == split)

    def to_dict(self) -> dict:
        """Return a JSON-compatible, versioned and portable representation."""
        return {
            "schema_version": 1,
            "split_algorithm": "python311_random_shuffle_ceil_v1",
            "category": self.category,
            "seed": self.seed,
            "validation_fraction": self.validation_fraction,
            "samples": [asdict(sample) for sample in self.samples],
        }


def _fingerprints(path: Path) -> tuple[str, str]:
    """Hash file bytes and original decoded pixels (including color/alpha).

    Pixel hashing detects losslessly re-encoded copies too. It does not detect
    perceptual near-duplicates, cropped images or repeated physical specimens.
    """
    raw = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if raw else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError(f"Expected an 8-bit image: {path}")
    header = json.dumps([image.shape, str(image.dtype)]).encode("ascii")
    return hashlib.sha256(raw).hexdigest(), hashlib.sha256(header + image.tobytes()).hexdigest()


def build_manifest(
    data_root: str | Path,
    category: str,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> SplitManifest:
    """Index a category, reserve normal validation images, and reject duplicates.

    Requires >=2 training normals and >=1 official test image. Validation size
    is ceil(n * fraction), and must leave at least one training sample.
    All identical files or decoded images are rejected, even within a split;
    this conservative rule avoids ambiguous duplicate assignments and counts.
    Ground-truth masks are never indexed. Symlinks outside the root and layouts
    other than category/{train,test}/defect_type/image are rejected.
    """
    if not isinstance(category, str) or not category or category in (".", "..") or any(
        char in category for char in ("/", "\\", ":")
    ):
        raise ValueError("Category must be a single directory name.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32).")
    if type(validation_fraction) not in (int, float) or not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be finite and strictly between 0 and 1.")
    root = Path(data_root).resolve()
    category_dir = root / category
    if not category_dir.is_dir():
        raise FileNotFoundError(f"Category directory not found: {category_dir}")
    indexed = []
    for source_split in ("train", "test"):
        directory = category_dir / source_split
        if not directory.is_dir():
            raise FileNotFoundError(f"Required directory not found: {directory}")
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"Image resolves outside dataset root: {path}")
            relative = path.relative_to(directory)
            if len(relative.parts) != 2:
                raise ValueError(f"Expected defect_type/image layout: {path}")
            defect_type = relative.parts[0]
            if source_split == "train" and defect_type != "good":
                raise ValueError(f"Training images must belong to train/good: {path}")
            file_hash, pixel_hash = _fingerprints(path)
            indexed.append(ImageSample(
                path=path.relative_to(root).as_posix(),
                split=source_split,
                label=int(defect_type != "good"),
                defect_type=defect_type,
                sha256=file_hash,
                pixel_sha256=pixel_hash,
            ))
    normals = [sample for sample in indexed if sample.split == "train"]
    if len(normals) < 2:
        raise ValueError("At least two train/good images are required.")
    if not any(sample.split == "test" for sample in indexed):
        raise ValueError("At least one official test image is required.")
    seen_files, seen_pixels = {}, {}
    for sample in indexed:
        duplicate = seen_files.get(sample.sha256) or seen_pixels.get(sample.pixel_sha256)
        if duplicate:
            raise ValueError(f"Duplicate images detected: {duplicate} and {sample.path}")
        seen_files[sample.sha256] = sample.path
        seen_pixels[sample.pixel_sha256] = sample.path
    n_validation = math.ceil(len(normals) * validation_fraction)
    if n_validation >= len(normals):
        raise ValueError("Validation fraction leaves no training images; reduce it.")
    shuffled = normals.copy()
    random.Random(seed).shuffle(shuffled)
    validation_paths = {sample.path for sample in shuffled[:n_validation]}
    records = tuple(
        ImageSample(
            path=sample.path,
            split="validation" if sample.path in validation_paths else sample.split,
            label=sample.label,
            defect_type=sample.defect_type,
            sha256=sample.sha256,
            pixel_sha256=sample.pixel_sha256,
        )
        for sample in sorted(indexed, key=lambda sample: sample.path)
    )
    return SplitManifest(category, seed, float(validation_fraction), records)


def save_manifest(manifest: SplitManifest, path: str | Path) -> None:
    """Save stable UTF-8 JSON without overwriting any previous experiment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest.to_dict(), stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")


def manifest_digest(manifest: SplitManifest) -> str:
    """Canonical digest shared by training, evaluation and experiment resumption."""
    payload = json.dumps(manifest.to_dict(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_manifest(path: str | Path, data_root: str | Path) -> SplitManifest:
    """Reload and verify all paths, memberships, labels and image fingerprints.

    Re-indexing is deliberate: missing, changed or added images, manipulated
    records and unsupported schemas must not silently change an experiment.
    The root may be relocated. Verification reads test pixels for integrity
    only; no test statistic is used for fitting or choosing the split.
    """
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or not {"category", "seed", "validation_fraction"} <= payload.keys():
        raise ValueError("Invalid split manifest.")
    manifest = build_manifest(
        data_root, payload["category"], payload["validation_fraction"], payload["seed"]
    )
    if manifest.to_dict() != payload:
        raise ValueError("Manifest mismatch: dataset, records or schema have changed.")
    return manifest


def main() -> None:
    """Create a split manifest from a manually downloaded MVTec AD category."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--category", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        manifest = build_manifest(args.data_root, args.category, args.validation_fraction, args.seed)
        save_manifest(manifest, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")
    counts = ", ".join(f"{split}={len(manifest.select(split))}" for split in SPLITS)
    print(f"Saved {args.category}: {counts} to {args.output}")


if __name__ == "__main__":
    main()
