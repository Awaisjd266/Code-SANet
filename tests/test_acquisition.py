import gzip
import io
import tarfile

import pytest

from sanet.acquisition import extract_verified


def archive(path, name="folder/label.txt", content=b"lane fixture"):
    with tarfile.open(path, "w:gz") as target:
        member = tarfile.TarInfo(name)
        member.size = len(content)
        target.addfile(member, io.BytesIO(content))


def test_extraction_verifies_stream_and_replaces_corrected_labels(tmp_path):
    source = tmp_path / "labels.tar.gz"
    archive(source)
    root = tmp_path / "data"
    root.mkdir()
    info = extract_verified(source, root)
    assert info["gzip_crc_verified"] and info["files"] == 1
    path = root / "folder/label.txt"
    path.write_bytes(b"old contents")  # exactly the same size as corrected content
    extract_verified(source, root, replace_existing=True)
    assert path.read_bytes() == b"lane fixture"


def test_extraction_rejects_path_traversal(tmp_path):
    source = tmp_path / "bad.tar.gz"
    archive(source, "../escaped.txt")
    with pytest.raises(ValueError, match="escapes"):
        extract_verified(source, tmp_path / "root")
    assert not (tmp_path / "escaped.txt").exists()


def test_extraction_checks_gzip_footer(tmp_path):
    source = tmp_path / "damaged.tar.gz"
    archive(source)
    data = bytearray(source.read_bytes())
    data[-8] ^= 1  # corrupt CRC, retaining tar content and compressed size
    source.write_bytes(data)
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(gzip.BadGzipFile):
        extract_verified(source, root)
