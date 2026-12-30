"""Exercise the SYCL ABI boundary without loading a DLL or GPU runtime."""
from contextlib import ExitStack, nullcontext
import ctypes as c
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tools.qwen4 import sycl_build, sycl_engine as eng, sycl_prepare


class EngineEntryTests(TestCase):
    """Run the real entry sequence, isolating the host, files and native calls."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.library = Path(__file__).resolve()
        self.root = self.library.parent
        self.paths = (self.library, self.root, self.root)
        self.host = stack.enter_context(patch.object(eng, "os"))
        self.host.name, self.host.environ = "nt", {}
        self.host.add_dll_directory.return_value = nullcontext()
        stack.enter_context(patch.object(eng, "sys")).byteorder = "little"
        self.native = stack.enter_context(patch.object(eng, "c"))
        self.native.sizeof.return_value = 8
        self.dll = self.native.CDLL.return_value
        self.dll.smol_device.return_value = eng.DEVICE.encode()
        stack.enter_context(patch.object(eng, "open", create=True,
                                         side_effect=lambda *a, **kw: BytesIO(b"sample")))
        self.build = stack.enter_context(patch.object(sycl_build, "validate", return_value=True))
        self.weights = stack.enter_context(patch.object(sycl_prepare, "validate"))
        self.upload = stack.enter_context(patch.object(eng, "_upload"))

    def test_enter_validates_before_using_the_bridge(self):
        with eng.Engine(*self.paths) as engine:
            self.build.assert_called_once_with(self.library, self.root, unverified=False)
            self.weights.assert_called_once_with(self.root)
            self.assertTrue(engine.verified)
            self.assertEqual(engine.device, eng.DEVICE)
            self.upload.assert_called_once()
        self.dll.smol_destroy.assert_called_once_with(self.dll.smol_create.return_value)

    def test_invalid_build_or_weights_prevent_runtime_loading(self):
        for validator in (self.build, self.weights):
            validator.side_effect = ValueError("Invalid manifest")
            with self.assertRaisesRegex(ValueError, "Invalid manifest"):
                with eng.Engine(*self.paths):
                    self.fail("Entered an unchecked engine")
            validator.side_effect = None
        self.native.WinDLL.assert_not_called()
        self.native.CDLL.assert_not_called()

    def test_device_mismatch_releases_bridge_without_upload(self):
        self.dll.smol_device.return_value = b"Other GPU / driver"
        with self.assertRaisesRegex(ValueError, "device or driver"):
            with eng.Engine(*self.paths, unverified=True):
                self.fail("Accepted an unverified device")
        self.build.assert_called_once_with(self.library, self.root, unverified=True)
        self.dll.smol_destroy.assert_called_once_with(self.dll.smol_create.return_value)
        self.upload.assert_not_called()

    def test_runtime_overrides_are_rejected_even_when_empty_or_using_a_local_build(self):
        for name in ("UR_ADAPTERS_FORCE_LOAD", "UR_ADAPTERS_SEARCH_PATH", "UR_ENABLE_LAYERS"):
            for value in ("", "override"):
                self.host.environ = {name: value}
                for unverified in (False, True):
                    with self.subTest(name=name, value=value, unverified=unverified):
                        with self.assertRaisesRegex(ValueError, name):
                            with eng.Engine(*self.paths, unverified=unverified):
                                self.fail("Allowed an unexpected runtime override")
        self.native.WinDLL.assert_not_called()
        self.native.CDLL.assert_not_called()


class FakeLibrary:
    """Return scores and KV as a function of position, without external weights."""

    def __init__(self):
        self.trace = []

    def batch_configure(self, decoder, width):
        self.trace.append(("batch", width))
        return 1

    def kv_start(self, handle, past, count):
        self.trace.append(("reset", past, count))
        self.n = 0
        return 1

    def _scores(self, index, addr, count):
        row = np.ctypeslib.as_array((c.c_float * count).from_address(addr))
        row.fill(0)
        row[index] = 1
        return 1

    def batch_prompt(self, decoder, inputs, n, rule, addr, count, trace, size):
        self.trace.append(("batch_prompt", n, rule, trace, size))
        self.n = n
        return self._scores(n - 1, addr, count)

    def prompt_step(self, decoder, token, addr, count, rule):
        self.trace.append(("step", token, rule))
        self.n += 1
        return self._scores(self.n - 1, addr, count)

    def kv_read_layer(self, handle, i, addr, count):
        self.trace.append(("kv", i, count))
        layer = np.ctypeslib.as_array((c.c_float * count).from_address(addr))
        layer.fill(i)
        return 1

    def prompt_row(self, decoder, i, addr, count):
        self.trace.append(("prefill_row", i))
        return self._scores(i, addr, count)


class EngineTests(TestCase):
    def setUp(self):
        self.engine = eng.Engine(None, None, None)
        self.engine._stack = ExitStack()
        self.engine._decoder = 1
        self.engine._handle = 2
        self.dll = self.engine._dll = FakeLibrary()

    def test_device_and_driver(self):
        eng._validate_device(eng.DEVICE)
        for value in ("Intel(R) Arc(TM) 130V GPU (8GB) / 1.15.38309",
                      "Other / 1.15.38308", "", None):
            with self.assertRaises(ValueError):
                eng._validate_device(value)

    def test_every_length_routes_by_full_prompt(self):
        rules = [1] + [16] * 3 + [8] * 12 + [2] * 16 + [1] * 224
        for n in range(1, 257):
            self.assertEqual(eng.batch(n), 8 if n <= 32 else 16)
            self.assertEqual(eng.down(n), rules[n - 1])
        for bad in (0, 257, -1, True, 2.5):
            for fn in (eng.batch, eng.down):
                with self.assertRaises(ValueError):
                    fn(bad)

    def test_invalid_requests_never_touch_native_decoder(self):
        for ids, steps in (([], 1), ([0], 0), ([0], 65), ([0], True), ([0] * 256, 2),
                           ([0] * 257, 1), ([-1], 1), ([True], 1), ([49152], 2)):
            with self.assertRaises(ValueError):
                self.engine.run(ids, steps)
        self.assertEqual(self.dll.trace, [])
        self.engine.__exit__(None, None, None)
        with self.assertRaises(RuntimeError):
            self.engine.run([0], 1)

    def test_fast_path_reset_width_switch_and_eos(self):
        first = self.engine.run([42] * 256, 1)
        self.assertEqual(first["tokens"], [255])
        second = self.engine.run([42, 43], 4, eos=2)
        self.assertEqual(second["tokens"], [1, 2])
        self.assertEqual(set(second), {"tokens", "logits"})
        self.assertEqual(self.dll.trace, [
            ("batch", 16), ("reset", None, 0), ("batch_prompt", 256, 1, None, 0),
            ("batch", 8), ("reset", None, 0), ("batch_prompt", 2, 16, None, 0),
            ("step", 1, 1)])

    def test_audit_actual_decode_before_full_prefill(self):
        row = self.engine.run([42, 43, 44], 2, audit=True)
        expected = np.eye(4, eng.VOCAB, dtype="<f4")
        self.assertEqual(row["tokens"], [2, 3])
        self.assertEqual(row["logits"], [sha256(r).hexdigest() for r in expected[2:]])
        self.assertEqual(row["full_prefill_sha256"], sha256(expected[:3]).hexdigest())
        state = np.arange(30, dtype="<f4")[:, None, None, None, None]
        hashes = [sha256(np.broadcast_to(state, (30, 2, 3, n, 64)).copy()).hexdigest() for n in (3, 4)]
        self.assertEqual(row["kv"], hashes)
        self.assertEqual(row["final_kv"], hashes[-1])
        self.assertEqual(self.dll.trace[-6:], [
            ("kv", 29, 6 * 4 * 64), ("reset", None, 0), ("batch_prompt", 3, 16, None, 0),
            ("prefill_row", 0), ("prefill_row", 1), ("prefill_row", 2)])

    def test_missing_native_output_fails_closed(self):
        for fn in ("batch_prompt", "prompt_step", "kv_read_layer", "prompt_row"):
            with patch.object(self.dll, fn, return_value=1), self.assertRaises(ValueError):
                self.engine.run([0], 2, audit=True)

    def test_stream_upload_rechecks_bytes_and_sequence(self):
        for data, indices, successful in ((b"abcd", (0, 1), True), (b"abce", (0, 1), False),
                                          (b"abc", (0, 1), False), (b"abcde", (0, 1), False),
                                          (b"abcd", (0, 0), False), (b"abcd", (1,), False)):
            reader = eng._Upload(BytesIO(data), b"X", sha256(b"Xabcd").hexdigest(), [2, 2])
            callback = eng._READ(reader)
            buf = c.create_string_buffer(2)
            ok = c.c_uint32(1)
            for i in indices:
                callback(i, buf, 2, c.byref(ok))
            self.assertEqual(ok.value, int(successful))
            if successful:
                self.assertEqual(buf.raw, b"cd")
                reader.check(None, True)
            else:
                with self.assertRaises(ValueError):
                    reader.check(None, False)
