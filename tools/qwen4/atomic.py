"""Publish complete reports and byte ranges without replacing concurrent output."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def publish(path, data):
    """Same-directory temporary file, then a single no-replace operation."""
    path = Path(path)
    f = NamedTemporaryFile(dir=path.parent, prefix=".aim-", suffix=".tmp", delete=False)
    temp = Path(f.name)
    try:
        with f:
            if f.write(data) != len(data):
                raise OSError("Incomplete write")
        # rename never replaces an existing file on Windows (also works on exFAT).
        # link has the corresponding no-replace semantics on POSIX.
        if os.name == "nt":
            temp.rename(path)
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_report(path, data):
    publish(path, json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False).encode("utf-8"))
