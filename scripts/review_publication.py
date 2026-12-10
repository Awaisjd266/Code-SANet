"""Check tracked/intended files for accidental private artifacts and broken local links."""

import json
import re
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=root, text=True
    )
    files = [root / p for p in output.splitlines()]
    problems = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() in [".docx", ".pt", ".pth", ".npy", ".npz", ".tfrecord"]:
            problems.append(f"Private/data/binary artifact: {relative}")
        if path.stat().st_size > 2 * 1024 * 1024:
            problems.append(f"Unexpected large file: {relative}")
        if path.suffix.lower() in [".jpg", ".png"]:
            permitted = (
                path.name.startswith("synthetic-")
                or path.name == "curves.png"
                or path.name
                in [
                    "application.jpg",
                    "application-results.jpg",
                    "application-pilot.jpg",
                    "comparison.png",
                ]
            )
            if not permitted:
                problems.append(f"Review image provenance: {relative}")
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            problems.append(f"Unexpected binary file: {relative}")
            continue
        # These signatures must be assembled to avoid matching this scanner's source.
        patterns = ["gh" + r"[pousr]_[A-Za-z0-9]{30,}", "sk" + r"-(?:proj-)?[A-Za-z0-9_-]{32,}"]
        if any(re.search(pattern, text) for pattern in patterns):
            problems.append(f"Potential credential signature: {relative}")
        if re.search(r"C:[/\\]Users[/\\]", text):
            problems.append(f"Private absolute user path: {relative}")
        if path.suffix == ".md":
            for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
                if link.startswith(("https://", "http://", "#", "mailto:")):
                    continue
                target = (path.parent / link.split("#")[0]).resolve()
                if not target.exists():
                    problems.append(f"Broken local link in {relative}: {link}")
    print(json.dumps(dict(files=len(files), problems=problems), indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
