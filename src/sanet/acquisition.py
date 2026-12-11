"""Resumable official CULane downloads and traversal-safe extraction.

Raw data stays outside the checkout. The public download source is documented by
the CULane authors; a completed extraction is recorded before its temporary archive
is removed, so large downloads do not require two complete dataset copies.
"""

import gzip
import hashlib
import json
import shutil
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8", newline="\n")
    temporary.replace(path)


def download_drive(file_id, destination, expected_bytes=None, reserve_bytes=16 * 1024**3):
    import requests

    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    state_path = destination.with_suffix(destination.suffix + ".download.json")
    if destination.exists():
        if expected_bytes is not None and destination.stat().st_size != expected_bytes:
            raise ValueError(f"Existing archive has wrong size: {destination.name}")
        return destination
    if partial.exists() and expected_bytes is not None:
        if partial.stat().st_size > expected_bytes:
            raise ValueError("Partial archive exceeds declared size; preserve it for inspection")
        if partial.stat().st_size == expected_bytes:
            partial.replace(destination)
            return destination
    failures = 0
    while failures < 8:
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            end = (
                ""
                if expected_bytes is None
                else str(min(offset + 16 * 1024**2 - 1, expected_bytes - 1))
            )
            response = requests.get(
                "https://drive.usercontent.google.com/download",
                params={
                    "id": file_id,
                    "export": "download",
                    "confirm": "t",
                    "offset": str(offset),
                    "chunk_end": end,
                },
                headers={"Range": f"bytes={offset}-{end}", "Cache-Control": "no-cache"},
                stream=True,
                timeout=(30, 60),
            )
            response.raise_for_status()
            if "text/html" in response.headers.get("Content-Type", ""):
                page = response.text
                response.close()
                if "Quota exceeded" in page or "download quota" in page.lower():
                    atomic_json(
                        state_path,
                        dict(
                            file=destination.name,
                            state="blocked_quota",
                            bytes=offset,
                            reason="Official Google Drive download quota exceeded",
                        ),
                    )
                    raise PermissionError(
                        "Official Google Drive download quota exceeded; partial archive preserved. Use the authors' Baidu mirror or retry after the quota resets."
                    )
                raise RuntimeError("Download returned an HTML page instead of an archive")
            content_range = response.headers.get("Content-Range", "")
            if response.status_code != 206 or not content_range.startswith(f"bytes {offset}-"):
                response.close()
                raise RuntimeError(
                    f"Server range mismatch: status={response.status_code}, received={content_range}, requested={offset}-{end}"
                )
            total = int(content_range.rsplit("/", 1)[1])
            if expected_bytes is not None and total != expected_bytes:
                response.close()
                raise ValueError("Official archive size changed; inspect source before continuing")
            if "text/" in response.headers.get("Content-Type", ""):
                response.close()
                raise RuntimeError("Download returned a web page instead of an archive")
            if shutil.disk_usage(destination.parent).free < total - offset + reserve_bytes:
                response.close()
                raise OSError("Insufficient free disk for archive plus configured reserve")
            began, last_update = time.monotonic(), 0.0
            with partial.open("ab") as stream:
                for block in response.iter_content(2 * 1024**2):
                    if not block:
                        continue
                    stream.write(block)
                    if stream.tell() > total:
                        raise RuntimeError("Server sent more bytes than declared")
                    now = time.monotonic()
                    if now - last_update >= 20:
                        downloaded = stream.tell()
                        status = dict(
                            file=destination.name,
                            downloaded=downloaded,
                            total=total,
                            fraction=downloaded / total,
                            bytes_per_second=(downloaded - offset) / max(now - began, 0.01),
                            updated_utc=datetime.now(timezone.utc).isoformat(),
                        )
                        atomic_json(state_path, status)
                        print(json.dumps(status), flush=True)
                        last_update = now
            response.close()
            if partial.stat().st_size < total:
                continue
            partial.replace(destination)
            return destination
        except PermissionError:
            raise
        except (requests.RequestException, IOError, RuntimeError) as exc:
            failures += 1
            atomic_json(
                state_path,
                dict(
                    file=destination.name,
                    state="retrying",
                    attempts=failures,
                    error=str(exc),
                    bytes=partial.stat().st_size if partial.exists() else 0,
                ),
            )
            print(f"{destination.name}: attempt {failures} interrupted: {exc}", flush=True)
            time.sleep(min(2**failures, 30))
    raise RuntimeError(f"Download stopped after {failures} attempts; partial archive preserved")


def extract_verified(archive, root, progress_path=None, replace_existing=False):
    """Extract regular files only, checking the complete gzip stream CRC on exit."""
    archive, root = Path(archive).resolve(), Path(root).resolve()
    count, written, images = 0, 0, 0
    last_update = time.monotonic()
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    with gzip.open(archive, "rb") as decompressed:
        with tarfile.open(fileobj=decompressed, mode="r|") as source:
            for member in source:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Unsupported archive member type: {member.name}")
                destination = (root / member.name).resolve()
                if not destination.is_relative_to(root):
                    raise ValueError("Archive path escapes dataset root")
                content = source.extractfile(member)
                if content is None:
                    raise ValueError("Missing archive member body")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if (
                    replace_existing
                    or not destination.exists()
                    or destination.stat().st_size != member.size
                ):
                    if shutil.disk_usage(root).free < member.size + 4 * 1024**3:
                        raise OSError("Extraction stopped before exhausting the disk reserve")
                    temporary = destination.with_suffix(destination.suffix + ".extracting")
                    with temporary.open("wb") as target:
                        shutil.copyfileobj(content, target, 1024**2)
                    if temporary.stat().st_size != member.size:
                        raise IOError("Truncated member; previous complete file is preserved")
                    temporary.replace(destination)
                count += 1
                written += member.size
                images += destination.suffix.lower() in [".jpg", ".jpeg", ".png"]
                if time.monotonic() - last_update >= 20:
                    status = dict(
                        archive=archive.name,
                        state="extracting",
                        files=count,
                        bytes=written,
                        images=images,
                    )
                    if progress_path:
                        atomic_json(progress_path, status)
                    print(json.dumps(status), flush=True)
                    last_update = time.monotonic()
        # tar iteration can stop at its end marker before the gzip footer.
        while decompressed.read(8 * 1024**2):
            pass
    return dict(
        archive=archive.name,
        sha256=digest.hexdigest(),
        files=count,
        bytes=written,
        images=images,
        gzip_crc_verified=True,
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
