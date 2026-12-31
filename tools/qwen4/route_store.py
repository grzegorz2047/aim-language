"""Bounded input store for the pinned, incomplete Qwen4 Hello recording.

Never modify either GGUF. Only a separate, explicitly enabled fetch may supply
a missing projection or PLE row. A first fetch is pinned by HTTPS and revision,
not by an independently verified digest of the entire shard.
"""

from hashlib import sha256
import json
from http.client import IncompleteRead
from pathlib import Path
import re
from threading import Lock
from time import sleep
import urllib.error
import urllib.request

from tools.qwen4.moe import projection
from tools.qwen4.atomic import publish
from tools.qwen4.verify import MODEL, PARTS, verify_files

REVISION = "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"
BASE = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{REVISION}/UD-Q4_K_XL/"
DENSE = "c6bf4854b5f007c96bfbeb81247c65ec49b420ca6819994718d0db4ce95374cb"
ACTIVE = "8f6ff26e7db86059c8d3794680b085a887f5c75c7edff9245aa19e96a22e8d15"
FILE = re.compile(r"([01])-([0-9]{1,12})-([0-9]{1,7})-([a-f0-9]{64})[.]part")


def _records(path, expected):
    with path.open("rb") as f:
        data = f.read((1 << 20) + 1)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unknown range manifest {path.name}")
    return [json.loads(row) for row in data.splitlines()]


def _read(path, offset, count, digest):
    with path.open("rb", buffering=0) as f:
        f.seek(offset)
        data = f.read(count)
    if len(data) != count or sha256(data).hexdigest() != digest:
        raise ValueError(f"Corrupt range in {path.name} at {offset}")
    return data


class _HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("Range downloads require HTTPS on every redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _request(request, *, timeout):
    return urllib.request.build_opener(_HTTPSOnly()).open(request, timeout=timeout)


def fetch(shard, offset, count):
    if (any(type(x) is not int for x in (shard, offset, count))
            or shard not in (0, 1) or not 0 < count <= 1 << 20
            or not 0 <= offset <= PARTS[shard][0] - count):
        raise ValueError("Invalid range")
    interval = f"{offset}-{offset+count-1}"
    request = urllib.request.Request(BASE + MODEL.format(shard+1),
        headers={"Range": "bytes=" + interval, "Accept-Encoding": "identity",
                 "User-Agent": "AIM-local-model-test/25"})
    for attempt in range(4):
        try:
            with _request(request, timeout=40) as r:
                if (r.status != 206 or not r.geturl().startswith("https://")
                        or r.headers.get("Content-Range") != f"bytes {interval}/{PARTS[shard][0]}"):
                    raise ValueError(f"Server did not confirm the requested range {interval}")
                data = r.read(count+1)
                if len(data) < count and attempt < 3:
                    raise IncompleteRead(data, count-len(data))
                if len(data) != count:
                    raise ValueError("Truncated or oversized range")
                return data
        except urllib.error.HTTPError as error:
            if error.code not in (500, 502, 503, 504) or attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, IncompleteRead):
            if attempt == 3:
                raise
        sleep(2 ** attempt)


class RouteStore:
    def __init__(self, directory, cache, *, download_bytes=0):
        self.paths = [directory / MODEL.format(i) for i in (1, 2)]
        if type(download_bytes) is not int or download_bytes < 0:
            raise ValueError("Expected a nonnegative byte budget")
        self.cache = cache.resolve()
        if self.cache.is_relative_to(directory.resolve()):
            raise ValueError("Keep the new cache outside the original recording")
        self.limit = download_bytes
        self.reserved = self.downloaded = self.requests = 0
        self.lock = Lock()
        tensors = verify_files(self.paths, sample=True)
        self.allowed = set()
        self.dense = _records(directory / "dense.jsonl", DENSE)
        shared = []
        for t in tensors.values():
            if t.name.startswith("blk.40."):
                continue
            if "_exps.weight" in t.name:
                self.allowed.update(projection(t, i) for i in range(t.shape[-1]))
            elif shared and shared[-1][1] == t.offset:
                shared[-1][1] += t.size
            else:
                shared.append([t.offset, t.offset+t.size])
        expected = {(pos, min(end-pos, 8 << 20)) for start, end in shared
                    for pos in range(start, end, 8 << 20)}
        if expected != {(o, n) for o, n, _ in self.dense} or len(self.dense) != len(expected):
            raise ValueError("The manifest does not cover all shared tensors")
        for o, n, digest in self.dense:
            _read(self.paths[0], o, n, digest)
        self.original = {(s, o, n): h for s, o, n, h in _records(directory / "active.jsonl", ACTIVE)}
        self.local = {}
        self.used = {}
        self.pins = None
        self.packed = None
        if download_bytes:
            self.cache.mkdir(parents=True, exist_ok=True)
        if self.cache.exists():
            for path in self.cache.glob("*.part"):
                m = FILE.fullmatch(path.name)
                if not m or path.is_symlink() or not path.is_file():
                    raise ValueError("Invalid cached part")
                key = tuple(map(int, m.groups()[:3]))
                if key in self.local or key in self.original or path.stat().st_size != key[2]:
                    raise ValueError("Duplicate or incomplete cached part")
                self.local[key] = (path, m[4])

    def require_ranges(self, manifest):
        """Bind offline reads to the independent manifest before model execution."""
        if self.limit or self.used or self.pins is not None or manifest["revision"] != REVISION:
            raise ValueError("Expected an unused offline store and the recorded revision")
        records = manifest["ranges"]
        pins = {(s, o, n): h for s, o, n, h in records}
        if len(pins) != len(records) or not pins:
            raise ValueError("Empty or duplicate recorded ranges")
        for key, digest in pins.items():
            saved = self.original.get(key) or self.local.get(key, (None, None))[1]
            if not saved or saved != digest:
                raise ValueError(f"Missing or changed range {key}")
        self.pins = pins

    def __call__(self, shard, offset, count):
        key = shard, offset, count
        if any(type(x) is not int for x in key) or not (
                (shard == 0 and (offset, count) in self.allowed)
                or (shard == 1 and count == 72 and 192 <= offset <= PARTS[1][0] - count
                    and (offset-192) % count == 0)):
            raise ValueError(f"Not a known aligned projection or PLE row {key}")
        if self.pins is not None and key not in self.pins:
            raise ValueError(f"Range outside the recorded route {key}")
        with self.lock:
            existing = self.local.get(key)
        if key in self.original:
            digest = self.original[key]
            data = _read(self.paths[shard], offset, count, digest)
        elif existing:
            path, digest = existing
            data = self.packed.read(key) if self.packed is not None else _read(path, 0, count, digest)
        else:
            with self.lock:
                if self.reserved + count > self.limit:
                    raise ValueError(f"Missing range {key}. No remaining download budget.")
                self.reserved += count
            data = fetch(*key)
            digest = sha256(data).hexdigest()
            path = self.cache / f"{shard}-{offset}-{count}-{digest}.part"
            with self.lock:
                if key not in self.local:
                    # Publish a range only after all of it was written successfully.
                    try:
                        publish(path, data)
                    except FileExistsError:
                        if path.is_symlink() or not path.is_file() or path.stat().st_size != count:
                            raise ValueError("Invalid concurrently published range")
                        _read(path, 0, count, digest)
                    self.local[key] = (path, digest)
                elif self.local[key][1] != digest:
                    raise ValueError("A projection changed across reads")
                self.requests += 1
                self.downloaded += count
        with self.lock:
            self.used[key] = digest
        return data

    def snapshot(self):
        with self.lock:
            common = sum(n for _, n, _ in self.dense) + sum(x[1] for x in PARTS)
            covered = common + sum(n for _, _, n in self.used)
            size = sum(x[0] for x in PARTS)
            return dict(revision=REVISION, full_shards_verified=False, download_bytes=self.downloaded,
                        checked_range_bytes=covered, total_bytes=size, checked_fraction=covered/size,
                        requests=self.requests, ranges=[[*k, v] for k, v in sorted(self.used.items())])
