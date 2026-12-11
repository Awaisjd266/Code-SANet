"""Process-scoped exclusive run lock; the OS releases it after an interruption."""

import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def run_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def lock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(stream, fcntl.LOCK_UN)

        try:
            lock()
        except OSError as exc:
            raise RuntimeError("Another process already owns this run directory") from exc
        try:
            yield
        finally:
            stream.seek(0)
            unlock()
