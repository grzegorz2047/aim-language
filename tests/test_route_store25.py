"""Synthetic range manifests and HTTP responses. Never contact a server."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from aim_lang.weights.gguf import Tensor
from tools.qwen4 import route_store as store


def digest(data):
    return sha256(data).hexdigest()


def manifest(path, rows):
    data = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    path.write_bytes(data)
    return digest(data)


class RouteStore(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "recording"
        self.root.mkdir()
        self.cache = self.root.parent / "cache"
        self.paths = [self.root / store.MODEL.format(i) for i in (1, 2)]
        stride = 4096 * 144
        self.expert = (0, 64, stride)
        self.missing = (0, 64 + stride, stride)
        self.payload = b"E" * stride
        shared = b"S" * 32
        with self.paths[0].open("wb") as f:
            f.write(bytes(32) + shared + self.payload)
            f.truncate(64 + 2 * stride)
        self.paths[1].write_bytes(bytes(192) + b"P" * 72 + bytes(72))
        tensors = [Tensor("input.weight", 0, (4,), 32, 16),
                   Tensor("output.weight", 0, (4,), 48, 16),
                   Tensor("blk.0.ffn_gate_exps.weight", 12, (2048, 512, 2), 64, 2 * stride)]
        self.verify = Mock(return_value={t.name: t for t in tensors})
        self.fetch = Mock(side_effect=AssertionError("Unexpected fetch"))
        parts = [(p.stat().st_size, 0, "", "") for p in self.paths]
        dense = manifest(self.root / "dense.jsonl", [[32, 32, digest(shared)]])
        active = manifest(self.root / "active.jsonl", [[*self.expert, digest(self.payload)],
                                                       [1, 192, 72, digest(b"P" * 72)]])
        pins = patch.multiple(store, PARTS=parts, DENSE=dense, ACTIVE=active,
                              verify_files=self.verify, fetch=self.fetch)
        pins.start()
        self.addCleanup(pins.stop)

    def test_offline_by_default_and_verify_each_recorded_read(self):
        reader = store.RouteStore(self.root, self.cache)
        self.verify.assert_called_once_with(self.paths, sample=True)
        self.assertEqual(reader(1, 192, 72), b"P" * 72)
        self.assertEqual(reader(*self.expert), self.payload)
        for missing in (self.missing, (1, 264, 72)):
            with self.assertRaisesRegex(ValueError, "budget"):
                reader(*missing)
        with self.paths[0].open("r+b") as f:
            f.seek(self.expert[1])
            f.write(b"!")
        with self.assertRaisesRegex(ValueError, "Corrupt range"):
            reader(*self.expert)
        self.fetch.assert_not_called()
        self.assertFalse(self.cache.exists())
        snapshot = reader.snapshot()
        self.assertFalse(snapshot["full_shards_verified"])
        self.assertEqual(snapshot["ranges"], [[*self.expert, digest(self.payload)],
                                              [1, 192, 72, digest(b"P" * 72)]])

    def test_dense_integrity_and_complete_coverage_before_use(self):
        for rows in ([], [[32, 16, digest(b"S" * 16)]], [[32, 32, digest(b"S" * 32)]] * 2):
            with patch.object(store, "DENSE", manifest(self.root / "dense.jsonl", rows)):
                with self.assertRaisesRegex(ValueError, "cover"):
                    store.RouteStore(self.root, self.cache)
        manifest(self.root / "dense.jsonl", [[32, 32, digest(b"S" * 32)]])
        with self.paths[0].open("r+b") as f:
            f.seek(63)
            f.write(b"!")
        with self.assertRaisesRegex(ValueError, "Corrupt range"):
            store.RouteStore(self.root, self.cache, download_bytes=72)
        self.assertFalse(self.cache.exists())
        self.fetch.assert_not_called()

    def test_changed_manifest_or_failed_header_check_is_fatal(self):
        for name in ("active.jsonl", "dense.jsonl"):
            path = self.root / name
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "manifest"):
                store.RouteStore(self.root, self.cache)
            path.write_bytes(data)
        self.verify.side_effect = ValueError("header mismatch")
        with self.assertRaisesRegex(ValueError, "header mismatch"):
            store.RouteStore(self.root, self.cache, download_bytes=72)
        self.fetch.assert_not_called()

    def test_only_exact_projection_and_ple_boundaries(self):
        reader = store.RouteStore(self.root, self.cache, download_bytes=1 << 20)
        stride = self.expert[2]
        for key in ((0, 32, 32), (0, 65, stride), (0, 64, stride - 1), (0, 64, 2 * stride),
                    (1, 120, 72), (1, 193, 72), (1, 264, 71), (1, 336, 72), (2, 192, 72),
                    (True, 192, 72), (1, 192., 72), (1, 192, 72.)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "aligned"):
                reader(*key)
        self.fetch.assert_not_called()
        self.assertEqual(reader.snapshot()["ranges"], [])

    def test_offline_manifest_is_checked_before_read_and_bounds_replay(self):
        reader = store.RouteStore(self.root, self.cache)
        row = [*self.expert, digest(self.payload)]
        for invalid in ([], [row, row], [[*self.missing, row[-1]]], [[*self.expert, "f"*64]]):
            with self.assertRaises(ValueError):
                reader.require_ranges(dict(revision=store.REVISION, ranges=invalid))
        reader.require_ranges(dict(revision=store.REVISION, ranges=[row]))
        with self.assertRaisesRegex(ValueError, "outside"):
            reader(1, 192, 72)
        self.assertEqual(reader(*self.expert), self.payload)
        self.assertEqual(reader.snapshot()["checked_range_bytes"], 32 + self.expert[-1])

    def test_budget_and_cache_survive_reopen_without_changing_originals(self):
        original = [digest(p.read_bytes()) for p in self.paths]
        self.fetch.side_effect = None
        data = self.fetch.return_value = b"X" * self.missing[2]
        reader = store.RouteStore(self.root, self.cache, download_bytes=len(data))
        self.assertEqual(reader(*self.missing), data)
        self.assertEqual(reader(*self.missing), data)
        with self.assertRaisesRegex(ValueError, "budget"):
            reader(1, 264, 72)
        info = reader.snapshot()
        self.assertEqual((info["requests"], info["download_bytes"]), (1, len(data)))
        self.assertEqual(info["ranges"], [[*self.missing, digest(data)]])
        self.assertEqual([digest(p.read_bytes()) for p in self.paths], original)
        offline = store.RouteStore(self.root, self.cache)
        self.assertEqual(offline(*self.missing), data)
        self.assertEqual(offline.snapshot()["download_bytes"], 0)
        path, = self.cache.iterdir()
        path.write_bytes(b"!" + data[1:])
        for current in (reader, offline):
            with self.assertRaisesRegex(ValueError, "Corrupt range"):
                current(*self.missing)
        path.write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            store.RouteStore(self.root, self.cache)
        self.fetch.assert_called_once_with(*self.missing)

    def test_cache_location_budget_and_failed_fetch(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            store.RouteStore(self.root, self.root / "cache", download_bytes=72)
        for budget in (True, -1, 72.):
            with self.assertRaises(ValueError):
                store.RouteStore(self.root, self.cache, download_bytes=budget)
        reader = store.RouteStore(self.root, self.cache, download_bytes=72)
        self.fetch.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            reader(1, 264, 72)
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(reader.snapshot()["ranges"], [])
        self.assertEqual(reader.snapshot()["download_bytes"], 0)

    def test_concurrent_publication_checks_the_winner_and_rejects_bad_bytes(self):
        self.fetch.side_effect = None
        data = self.fetch.return_value = b"R" * 72
        def publish_other(path, raw):
            path.write_bytes(other)
            raise FileExistsError
        for other in (data, b"S" * 72, data + b"x"):
            reader = store.RouteStore(self.root, self.cache, download_bytes=72)
            with patch.object(store, "publish", side_effect=publish_other):
                if data == other:
                    self.assertEqual(reader(1, 264, 72), data)
                else:
                    with self.assertRaises(ValueError):
                        reader(1, 264, 72)
            path, = self.cache.iterdir()
            self.assertEqual(path.read_bytes(), other)
            path.unlink()

    def test_existing_cache_cannot_shadow_original_or_offer_two_versions(self):
        self.cache.mkdir()
        data = b"!" * 72
        shadow = self.cache / f"1-192-72-{digest(data)}.part"
        shadow.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            store.RouteStore(self.root, self.cache)
        shadow.unlink()
        for contents in (data, b"?" * 72):
            (self.cache / f"1-264-72-{digest(contents)}.part").write_bytes(contents)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            store.RouteStore(self.root, self.cache)
        self.fetch.assert_not_called()


class HTTPRanges(unittest.TestCase):
    def setUp(self):
        deny = patch.object(store.urllib.request, "build_opener",
                            side_effect=AssertionError("No network in synthetic tests"))
        deny.start()
        self.addCleanup(deny.stop)

    def response(self, status=206, interval="8-11", content=b"data", url="https://example.test/"):
        result = BytesIO(content)
        result.status = status
        result.headers = {"Content-Range": f"bytes {interval}/{store.PARTS[0][0]}"}
        result.geturl = lambda: url
        return result

    def test_requests_exact_range_on_pinned_revision(self):
        with patch.object(store, "_request", return_value=self.response()) as open_url:
            self.assertEqual(store.fetch(0, 8, 4), b"data")
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, store.BASE + store.MODEL.format(1))
        self.assertIn(store.REVISION, request.full_url)
        self.assertEqual(request.get_header("Range"), "bytes=8-11")
        self.assertEqual(request.get_header("Accept-encoding"), "identity")

    def test_reject_unconfirmed_truncated_or_oversized_responses(self):
        missing, wrong_total = self.response(), self.response()
        missing.headers.clear()
        wrong_total.headers["Content-Range"] = "bytes 8-11/12"
        for response in (missing, wrong_total, self.response(status=200), self.response(interval="9-12"),
                         self.response(content=b"data!"),
                         self.response(url="http://example.test/")):
            with patch.object(store, "_request", return_value=response):
                with self.assertRaises(ValueError):
                    store.fetch(0, 8, 4)

    def test_short_reads_are_retried_with_a_limit(self):
        with patch.object(store, "sleep"), patch.object(store, "_request") as get:
            get.side_effect = [self.response(content=b"d"), self.response()]
            self.assertEqual(store.fetch(0, 8, 4), b"data")
            get.reset_mock()
            get.side_effect = [self.response(content=b"d") for _ in range(4)]
            with self.assertRaisesRegex(ValueError, "Truncated"):
                store.fetch(0, 8, 4)
            self.assertEqual(get.call_count, 4)

    def test_reject_insecure_intermediate_redirect_before_following(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            store._HTTPSOnly().redirect_request(None, None, 302, "", {}, "http://example.test")

    def test_out_of_bounds_requests_never_open_url(self):
        with patch.object(store, "_request") as open_url:
            for key in ((-1, 0, 1), (2, 0, 1), (0, -1, 1), (0, 0, 0),
                        (False, 0, 1), (0, 0., 1), (0, 0, True),
                        (0, 0, (1 << 20) + 1), (1, store.PARTS[1][0] - 3, 4)):
                with self.assertRaises(ValueError):
                    store.fetch(*key)
            open_url.assert_not_called()
