"""Coalesce verified extra Qwen4 ranges into a single offline file.

The file contains only raw bytes in sorted (shard, offset, count) order.
The independent recording and the original cache supply the index and SHA-256
pins on every replay. Original GGUF ranges stay in their source files.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import route_store


def _layout(store):
    if store.pins is None or store.limit:
        raise ValueError("Call require_ranges on an offline store first")
    index = {}
    position = 0
    for key in sorted(store.pins):
        shard, offset, count = key
        if any(type(x) is not int for x in key) or not 0 < count <= 1 << 20:
            raise ValueError(f"Invalid range {key}")
        if key in store.original:
            continue
        if not ((shard == 0 and (offset, count) in store.allowed)
                or (shard == 1 and count == 72 and 192 <= offset <= route_store.PARTS[1][0] - count
                    and (offset - 192) % count == 0)):
            raise ValueError(f"Unknown range {key}")
        index[key] = (position, store.pins[key])
        position += count
    return index, position


class PackedRanges:
    """Share one seekable handle. Hash each returned range outside the lock."""

    def __init__(self, path, store):
        self._index, self.size = _layout(store)
        self.count = len(self._index)
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular range pack")
        self._lock = Lock()
        self._file = path.open("rb", buffering=0)
        try:
            if os.fstat(self._file.fileno()).st_size != self.size:
                raise ValueError("Incorrect range pack length")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._file.close()

    def read(self, key):
        if (not isinstance(key, tuple) or len(key) != 3 or any(type(x) is not int for x in key)
                or key not in self._index):
            raise ValueError(f"Range outside the pack {key}")
        position, digest = self._index[key]
        with self._lock:
            self._file.seek(position)
            data = self._file.read(key[2])
        if len(data) != key[2] or sha256(data).hexdigest() != digest:
            raise ValueError(f"Corrupt packed range {key}")
        return data


def pack_ranges(directory, cache, record, output):
    """Publish a new pack only after checking every extra source range."""
    destination = output.resolve()
    if (output.exists() or output.is_symlink() or not destination.parent.is_dir()
            or destination.is_relative_to(directory.resolve())
            or destination.is_relative_to(cache.resolve())):
        raise ValueError("Use a new output outside the source directory and cache")
    with record.open("rb") as f:
        raw = f.read((64 << 20) + 1)
    if len(raw) > 64 << 20:
        raise ValueError("Recording is too large")
    manifest = json.loads(raw)["store"]
    store = route_store.RouteStore(directory, cache)
    store.require_ranges(manifest)
    index, size = _layout(store)
    checksum = sha256()
    temp = NamedTemporaryFile(dir=destination.parent, delete=False)
    try:
        with temp:
            for key, (_, digest) in index.items():
                data = store(*key)
                if len(data) != key[2] or sha256(data).hexdigest() != digest:
                    raise ValueError(f"Source differs from recorded range {key}")
                checksum.update(data)
                if temp.write(data) != len(data):
                    raise OSError("Short write to range pack")
        # Windows rename and POSIX link both refuse an existing destination.
        if os.name == "nt":
            os.rename(temp.name, destination)
        else:
            os.link(temp.name, destination)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return dict(ranges=len(index), bytes=size, sha256=checksum.hexdigest(),
                revision=manifest["revision"], record_sha256=sha256(raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(pack_ranges(args.directory, args.cache, args.record, args.output)))


if __name__ == "__main__":
    main()
