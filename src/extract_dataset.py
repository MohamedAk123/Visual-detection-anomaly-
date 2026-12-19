"""Safely extract selected MVTec AD categories without replacing existing files."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile

CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)


def extract_archive(archive: str | Path, destination: str | Path,
                    categories: tuple[str, ...] = CATEGORIES) -> dict[str, int]:
    """Stream a tar.xz once, validating paths and rejecting links/changed files.

    Identical existing files are checked and reused, making interruption recovery
    possible. Nothing is deleted. Root notices are also retained. Only explicitly
    selected official categories are extracted; all selected categories must exist.
    """
    if not categories or len(set(categories)) != len(categories) or not set(categories) <= set(CATEGORIES):
        raise ValueError("Select unique official MVTec AD categories.")
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    counts = {category: 0 for category in categories}
    with tarfile.open(archive, mode="r|xz") as source:
        for member in source:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or "\\" in member.name or ":" in member.name:
                raise ValueError(f"Unsafe archive path: {member.name}")
            if not name.parts:
                continue
            category = name.parts[0]
            if category not in categories and member.name not in ("readme.txt", "license.txt"):
                continue
            target = root.joinpath(*name.parts)
            if not target.resolve().is_relative_to(root) or target.is_symlink():
                raise ValueError(f"Unsafe extraction target: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported archive member: {member.name}")
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError(f"Cannot read archive member: {member.name}")
            with stream:
                if target.exists():
                    existing_hash = hashlib.sha256(target.read_bytes()).digest()
                    archive_hash = hashlib.file_digest(stream, "sha256").digest()
                    if existing_hash != archive_hash:
                        raise FileExistsError(f"Existing file differs from archive: {target}")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as output:
                        shutil.copyfileobj(stream, output)
            if category in counts:
                counts[category] += 1
    missing = [category for category, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Categories absent from archive: {missing}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--destination", default=Path("data/raw/mvtec_ad"), type=Path)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    args = parser.parse_args()
    try:
        counts = extract_archive(args.archive, args.destination, tuple(args.categories))
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"Extraction failed: {exc}\n")
    for category, count in counts.items():
        print(f"{category}: {count} files verified/extracted", flush=True)


if __name__ == "__main__":
    main()
