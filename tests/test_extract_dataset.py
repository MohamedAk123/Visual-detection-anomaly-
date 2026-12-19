"""Test streaming extraction without touching the real dataset archive."""

import io
import tarfile

import pytest

from src.extract_dataset import extract_archive


def archive_with(tmp_path, entries):
    path = tmp_path / "fixture.tar.xz"
    with tarfile.open(path, "w:xz") as archive:
        for name, content in entries:
            member = tarfile.TarInfo(name)
            if content is None:
                member.type = tarfile.SYMTYPE
                member.linkname = "../../outside"
                archive.addfile(member)
            else:
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
    return path


def test_selected_categories_and_identical_file_resumption(tmp_path):
    archive = archive_with(tmp_path, [
        ("readme.txt", b"notice"), ("bottle/train/good/000.png", b"image"),
        ("cable/train/good/000.png", b"other"),
    ])
    dest = tmp_path / "output"
    assert extract_archive(archive, dest, ("bottle",)) == {"bottle": 1}
    assert (dest / "readme.txt").read_bytes() == b"notice"
    assert not (dest / "cable").exists()
    assert extract_archive(archive, dest, ("bottle",)) == {"bottle": 1}
    image = dest / "bottle/train/good/000.png"
    image.write_bytes(b"changed")
    with pytest.raises(FileExistsError):
        extract_archive(archive, dest, ("bottle",))
    assert image.read_bytes() == b"changed"


@pytest.mark.parametrize("name", ["../outside", "/outside", "bottle/../outside", "bottle/a\\b", "C:outside"])
def test_reject_unsafe_paths(tmp_path, name):
    archive = archive_with(tmp_path, [(name, b"data")])
    with pytest.raises(ValueError, match="Unsafe"):
        extract_archive(archive, tmp_path / "out", ("bottle",))


def test_reject_links(tmp_path):
    archive = archive_with(tmp_path, [("bottle/link", None)])
    with pytest.raises(ValueError, match="Unsupported"):
        extract_archive(archive, tmp_path / "out", ("bottle",))


def test_require_selected_categories(tmp_path):
    archive = archive_with(tmp_path, [("bottle/file", b"data")])
    with pytest.raises(ValueError, match="absent"):
        extract_archive(archive, tmp_path / "out", ("cable",))
