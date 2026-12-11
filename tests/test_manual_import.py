import importlib.util
import io
import sys
import tarfile
from pathlib import Path


def write_archive(path, member_name, content):
    with tarfile.open(path, "w:gz") as target:
        member = tarfile.TarInfo(member_name)
        member.size = len(content)
        target.addfile(member, io.BytesIO(content))


def test_baidu_parts_and_corrected_annotations_survive_reimport(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/import_culane_archives.py"
    spec = importlib.util.spec_from_file_location("manual_import", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source, root = tmp_path / "archives", tmp_path / "data"
    source.mkdir()
    names = [
        "list.tar.gz",
        "driver_100_30frame.tar.gz",
        "driver_161_90frame.tar.gz",
        "driver_182_30frame.tar.gz",
        "driver_193_90frame.tar.gz",
        "driver_37_30frame.tar.gz",
        "driver_23_30frame_part1.tar.gz",
        "driver_23_30frame_part2.tar.gz",
        "annotations_new.tar.gz",
    ]
    corrected_path = "driver_23_30frame/sequence/example.lines.txt"
    for name in names:
        member_name = (
            corrected_path
            if name in ["driver_23_30frame_part1.tar.gz", "annotations_new.tar.gz"]
            else f"fixture/{name}.txt"
        )
        write_archive(
            source / name,
            member_name,
            b"corrected" if name == "annotations_new.tar.gz" else b"old label",
        )
    monkeypatch.setattr(sys, "argv", [str(script), "--root", str(root), "--archives", str(source)])
    module.main()
    assert (root / corrected_path).read_bytes() == b"corrected"
    assert all((source / name).exists() for name in names)
    # Re-extracting a training archive must reapply corrections even with an old correction marker.
    (root / "downloads/driver_23_30frame_part1.tar.gz.extracted.json").unlink()
    (root / corrected_path).write_bytes(b"wrong raw")
    module.main()
    assert (root / corrected_path).read_bytes() == b"corrected"
