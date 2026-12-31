"""Synthetic wire-level ONNX packing tests. No model evaluation."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from onnx import helper, ModelProto, numpy_helper, TensorProto as T

from aim_lang.weights.archive import compress
from tools.qwen4 import inline_pack as pack


def fp32(name, words):
    return numpy_helper.from_array(words.view("<f4"), name)


def serialize(*tensors):
    graph = helper.make_graph([], "synthetic", [], [], list(tensors))
    model = helper.make_model(graph)
    model.doc_string = "preserve all original bytes"
    return model.SerializeToString()


class InlinePackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "inline.onnx"

    def test_exact_costs_with_identical_boundaries_and_literal_metadata(self):
        rng = np.random.default_rng(26)
        a = rng.integers(0, 65536, 4096, dtype="<u4") << 16
        b = np.array([0x80000000, 0x7f800123, 0x00000001, 0xff800000] * 511, dtype="<u4")
        source = serialize(fp32("high", a), fp32("mixed", b),
                           numpy_helper.from_array(np.arange(37, dtype="i4"), "integers"),
                           helper.make_tensor("typed", T.FLOAT, [2], [1., -1.]))
        self.path.write_bytes(source)
        first, second = source.index(a.tobytes()), source.index(b.tobytes())
        blocks = [source[:first], a.tobytes(), source[first+a.nbytes:second], b.tobytes(),
                  source[second+b.nbytes:]]
        header = 16 + 32 + 9 * len(blocks)
        literal = sum(map(len, blocks[::2]))
        packed = literal
        for array in (a, b):
            lanes = array.view("u1").reshape(-1, 4).T.copy()
            choices = [array.nbytes, len(compress(array)), len(compress(lanes))]
            if array is a:
                choices.append(len(compress(lanes[2:])))
            packed += min(choices)
        out = BytesIO()
        stats = pack.measure(self.path, out.write)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(out.getvalue(), source)
        self.assertTrue(stats["exact"])
        self.assertEqual(stats["sha256"], sha256(source).hexdigest())
        self.assertEqual(stats["restored_sha256"], stats["sha256"])
        self.assertEqual(stats["blocks"], 5)
        self.assertEqual(stats["modes"]["literal"], 3)
        self.assertEqual(stats["fp32_values"], len(a) + len(b))
        self.assertEqual(stats["zero_low16_values"], len(a) + 2 * 511)
        self.assertEqual(stats["literal_bytes"], literal)
        self.assertEqual(stats["header_bytes"], header)
        self.assertEqual(stats["bytelanes_zstd_bytes"], header + literal + sum(
            len(compress(x.view("u1").reshape(-1, 4).T.copy())) for x in (a, b)))
        self.assertEqual(stats["raw_bytes"], len(source))
        self.assertEqual(stats["packed_bytes"], packed + header)
        self.assertEqual(stats["payload_bytes"], packed)
        self.assertEqual(stats["zstd_bytes"], header + sum(len(compress(x)) for x in blocks))
        self.assertEqual(stats["zstd_fp32_bytes"], header + literal + sum(len(compress(x)) for x in blocks[1::2]))
        fast = pack.measure(self.path, level=1)
        self.assertEqual(fast["level"], 1)
        self.assertEqual(fast["restored_sha256"], stats["sha256"])
        self.assertEqual(pack.measure(self.path), stats)

    def test_large_initializer_is_split_on_word_boundaries(self):
        words = np.zeros((4 << 20) // 4 + 1, "<u4")
        words[-1] = 1
        data = serialize(fp32("large", words))
        self.path.write_bytes(data)
        out, archive = BytesIO(), BytesIO()
        with patch.object(pack, "_encode", wraps=pack._encode) as encode:
            stats = pack.measure(self.path, out, archive=archive)
        self.assertEqual([len(c.args[0]) for c in encode.call_args_list if c.args[1]], [4 << 20, 4])
        self.assertEqual(stats["zero_low16_values"], len(words) - 1)
        self.assertEqual(out.getvalue(), data)
        out.close()
        archive.seek(0)
        recovered = BytesIO()
        report = pack.restore(archive, recovered, expected_sha256=sha256(data).hexdigest(),
                              max_bytes=len(data))
        self.assertEqual(recovered.getvalue(), data)
        self.assertEqual(report["packed_bytes"], len(archive.getvalue()))
        self.assertEqual(report["archive_sha256"], sha256(archive.getvalue()).hexdigest())
        self.assertEqual(report, {key: stats[key] for key in report})

    def archive_pair(self):
        data = serialize(fp32("matrix", np.arange(5000, dtype="<u4") << 16))
        self.path.write_bytes(data)
        archive = BytesIO()
        pack.measure(self.path, archive=archive)
        return data, archive.getvalue()

    def test_independent_stream_from_disk_without_original(self):
        data, _ = self.archive_pair()
        path = self.path.with_suffix(".pack")
        with path.open("w+b") as f:
            result = pack.measure(self.path, archive=f)
            self.path.unlink()
            f.seek(0)
            out = BytesIO()
            summary = pack.restore(f, out.write, expected_sha256=sha256(data).hexdigest().upper(),
                                   max_bytes=len(data)+1)
            self.assertEqual(out.getvalue(), data)
            self.assertEqual(summary["packed_bytes"], path.stat().st_size)
            self.assertEqual(result["archive_sha256"], summary["archive_sha256"])

    def test_invalid_archive_never_commits_partial_buffer(self):
        data, archive = self.archive_pair()
        original = sha256(data).hexdigest()
        wrong_digest = archive[:-1] + bytes([archive[-1] ^ 1])
        altered = bytearray(archive)
        altered[pack._PREFIX.size + pack._RECORD.size] ^= 1  # First literal byte.
        bad = [(archive, "0" * 64), (wrong_digest, original), (bytes(altered), original),
               (archive[:-1], original), (archive[:30], original),
               (archive + b"garbage", original), (b"!" + archive[1:], original)]
        for damaged, expected in bad:
            out = BytesIO()
            out.write(b"preserve")
            with self.assertRaises(ValueError):
                pack.restore(BytesIO(damaged), out, expected_sha256=expected, max_bytes=len(data))
            self.assertEqual(out.getvalue(), b"preserve")

    def test_external_digest_and_limits_checked_before_payload_reads(self):
        data, archive = self.archive_pair()
        digest = sha256(data).hexdigest()
        for limit, checksum in ((True, digest), (0, digest), (len(data)-1, digest),
                                (len(data), ""), (len(data), "x"*64)):
            stream = BytesIO(archive)
            with self.assertRaises(ValueError):
                pack.restore(stream, BytesIO(), expected_sha256=checksum, max_bytes=limit)
            self.assertLessEqual(stream.tell(), pack._PREFIX.size)
        for raw, stored in ((len(data)+1, 1), (64, 0xffffffff), (0, 0)):
            header = pack._PREFIX.pack(pack._MAGIC, len(data)) + pack._RECORD.pack(1, raw, stored)
            stream = BytesIO(header + b"payload")
            with self.assertRaises(ValueError):
                pack.restore(stream, BytesIO(), expected_sha256=digest, max_bytes=len(data))
            self.assertEqual(stream.tell(), len(header))

    def test_reject_aliased_streams_and_short_archive_write(self):
        data, archive = self.archive_pair()
        out = BytesIO()
        with self.assertRaises(ValueError):
            pack.measure(self.path, out, archive=out.write)
        with self.assertRaises(OSError):
            pack.measure(self.path, archive=lambda b: 0)
        stream = BytesIO(archive)
        with self.assertRaises(ValueError):
            pack.restore(stream, stream, expected_sha256=sha256(data).hexdigest(), max_bytes=len(data))

    def test_high_word_unpack_preserves_bit_patterns_and_never_rounds(self):
        words = np.array([0x80000000, 0xffc10000, 0x00010000, 0x01000000] * 512, "<u4")
        lanes = words.view("u1").reshape(-1, 4).T.copy()
        payload = compress(lanes[2:])
        record = pack._RECORD.pack(3, words.nbytes, len(payload)) + payload
        self.assertEqual(pack._decode(record), words.tobytes())
        words[0] |= 1
        encoded, _, zeros, _ = pack._encode(words.tobytes(), True)
        self.assertNotEqual(encoded[0], 3)
        self.assertEqual(zeros, len(words)-1)
        self.assertEqual(pack._decode(encoded), words.tobytes())

    def test_bounded_decode_rejects_bad_tag_size_length_and_trailing_frame(self):
        frame = compress(bytes(64))
        header = pack._RECORD.pack
        for bad in (b"", header(5, 1, 1) + b"x", header(0, 5, 1) + b"x",
                    header(1, pack._LIMIT + 1, len(frame)) + frame,
                    header(1, 1, len(frame)) + frame, header(1, 64, len(frame)) + frame[:-1],
                    header(1, 64, 2 * len(frame)) + 2 * frame,
                    header(2, 65, len(frame)) + frame, header(3, 64, len(frame)) + frame):
            with self.assertRaises(ValueError):
                pack._decode(bad)

    def test_refuse_external_duplicate_truncated_or_ambiguous_initializer(self):
        t = fp32("a", np.arange(32, dtype="<u4"))
        bad = [serialize(t, t), serialize(t)[:-1]]
        t.raw_data = b"bad"
        bad.append(serialize(t))
        t.ClearField("raw_data")
        t.data_location = T.EXTERNAL
        t.external_data.add(key="location", value="never-open.bin")
        bad.append(serialize(t))
        for blob in bad:
            self.path.write_bytes(blob)
            out = BytesIO()
            with self.assertRaises(ValueError):
                pack.measure(self.path, out)
            self.assertEqual(out.getvalue(), b"")

    def test_external_tensor_in_constant_subgraph_function_or_sparse_data(self):
        tensor = T(name="outside", data_type=T.FLOAT, dims=[1], data_location=T.EXTERNAL)
        tensor.external_data.add(key="location", value="never-open.bin")
        constant = helper.make_node("Constant", [], ["x"], value=tensor)
        branch = helper.make_graph([constant], "branch", [], [])
        nested = helper.make_node("If", ["condition"], ["x"], then_branch=branch)
        for location in ("constant", "subgraph", "function", "sparse", "training"):
            model = ModelProto.FromString(serialize())
            if location == "function":
                model.functions.add(name="function").node.append(constant)
            elif location == "sparse":
                model.graph.sparse_initializer.add().values.CopyFrom(tensor)
            elif location == "training":
                model.training_info.add().algorithm.initializer.append(tensor)
            else:
                model.graph.node.append(nested if location == "subgraph" else constant)
            self.path.write_bytes(model.SerializeToString())
            archive = BytesIO()
            with self.subTest(location=location), self.assertRaisesRegex(ValueError, "External"):
                pack.measure(self.path, archive=archive)
            self.assertEqual(archive.getvalue(), b"")

    def test_large_inline_constant_remains_literal(self):
        tensor = fp32("inline", np.zeros(300000, dtype="<u4"))
        model = ModelProto.FromString(serialize())
        model.graph.node.append(helper.make_node("Constant", [], ["out"], value=tensor))
        raw = model.SerializeToString()
        self.path.write_bytes(raw)
        out = BytesIO()
        report = pack.measure(self.path, out)
        self.assertEqual(report["literal_bytes"], len(raw))
        self.assertEqual(out.getvalue(), raw)

    def test_large_typed_constants_explain_limits_before_any_write(self):
        large = T(name="large", data_type=T.FLOAT, dims=[262144], float_data=[1.] * 262144)
        for field, values, message in (("value", large, "1 MiB.*Constant.*raw_data"),
                                       ("value_floats", [1.] * 65536, "65535.*value_floats.*raw_data"),
                                       ("value_ints", [1] * 65536, "65535.*value_ints.*raw_data")):
            model = ModelProto.FromString(serialize())
            model.graph.node.append(helper.make_node("Constant", [], ["out"], **{field: values}))
            self.path.write_bytes(model.SerializeToString())
            out, archive = BytesIO(), BytesIO()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                pack.measure(self.path, out, archive=archive)
            self.assertEqual((out.getvalue(), archive.getvalue()), (b"", b""))

    def test_distinct_pipes_can_have_the_same_device_and_inode(self):
        class Pipe(BytesIO):
            def fileno(self):
                return 1

        a, b = Pipe(), Pipe()
        info = os.stat_result((stat.S_IFIFO,) + (0,) * 9)
        with patch.object(pack.os, "fstat", return_value=info):
            pack._separate(a, b.write)
            with self.assertRaises(ValueError):
                pack._separate(a, a.write)

    def test_publication_rechecks_source_despite_unchanged_size_and_mtime(self):
        from tools.qwen4 import pack_inline_onnx as cli
        data, _ = self.archive_pair()
        original = self.path.stat()
        archive = self.path.with_suffix(".aimon")
        output = self.path.with_suffix(".json")

        def mutate(*args, **kwargs):
            report = pack.restore(*args, **kwargs)
            with self.path.open("r+b") as f:
                f.write(bytes([data[0] ^ 1]))
            os.utime(self.path, ns=(original.st_atime_ns, original.st_mtime_ns))
            self.assertEqual(cli._snapshot(original), cli._snapshot(self.path.stat()))
            return report

        with patch.object(cli, "restore", mutate), self.assertRaisesRegex(ValueError, "Source SHA-256"):
            cli.pack(self.path, archive, output)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_corruption_and_incomplete_writes_fail_closed(self):
        data = serialize(fp32("a", np.arange(64, dtype="<u4")))
        self.path.write_bytes(data)
        with patch.object(pack, "_decode", return_value=b"wrong"), self.assertRaisesRegex(ValueError, "Different"):
            pack.measure(self.path)
        with self.assertRaisesRegex(OSError, "Short write"):
            pack.measure(self.path, lambda b: len(b)-1)
        with self.path.open("r+b") as output, self.assertRaisesRegex(ValueError, "source"):
            pack.measure(self.path, output.write)
        self.assertEqual(self.path.read_bytes(), data)
