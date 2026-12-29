"""Cross-run checks for the Qwen4 trace CLI, without model or network."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.qwen4 import record


class Recording(unittest.TestCase):
    def setUp(self):
        self.trace = dict(prompt="test", routes=[[], []], tokens=[2, 3], digests=[["x", 1, "d"]],
                          ple_digests=[[4, "e"]], store=dict(revision="a", ranges=[[1, 2, 3, "d"]]),
                          steps=[dict(input=[i], token=i+1, sha256="d", ple_indices=[4])
                                 for i in (1, 2)])

    def test_compare_every_component_except_performance(self):
        changed = deepcopy(self.trace)
        changed["steps"][1]["infer_seconds"] = 0.001
        record.verify_against(changed, self.trace)
        for key in ("routes", "tokens", "prompt", "digests", "ple_digests"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                record.verify_against(dict(self.trace, **{key: []}), self.trace)
        for key in ("input", "token", "ple_indices", "sha256"):
            changed = deepcopy(self.trace)
            changed["steps"][1][key] = None
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "step 1"):
                record.verify_against(changed, self.trace)
        for key in ("ranges", "revision"):
            changed = deepcopy(self.trace)
            changed["store"][key] = None
            with self.assertRaises(ValueError):
                record.verify_against(changed, self.trace)

    def test_reject_report_in_recording_or_cache_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, cache = root / "source", root / "cache"
            source.mkdir()
            cache.mkdir()
            for output in (source / "report.json", cache / "report.part"):
                argv = ["record", str(source), "--output", str(output), "--cache", str(cache)]
                with (self.subTest(output=output), patch.object(sys, "argv", argv),
                      patch.object(record, "RouteStore") as store, patch.object(sys, "stderr")):
                    with self.assertRaises(SystemExit) as exc:
                        record.main()
                    self.assertEqual(exc.exception.code, 2)
                    store.assert_not_called()
                    self.assertFalse(output.exists())

    def test_comparison_hash_and_range_pins_come_from_original_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, output = root / "trace.json", root / "new.json"
            content = json.dumps(self.trace).encode()
            baseline.write_bytes(content)
            argv = ["record", str(root / "recording"), "--output", str(output), "--cache",
                    str(root / "cache"), "--compare", str(baseline), "--steps", "2", "--prompt", "test"]
            with (patch.object(sys, "argv", argv), patch.object(record, "RouteStore") as store,
                  patch.object(record, "collect") as collect, patch.object(record, "trace_stats"),
                  patch("builtins.print")):
                instance = store.return_value
                instance.snapshot.return_value = dict(self.trace["store"], requests=0, download_bytes=0)
                record.trace_stats.return_value = {}
                def simulate(*args, **kwargs):
                    instance.require_ranges.assert_called_once_with(self.trace["store"])
                    baseline.write_text("changed", encoding="utf-8")
                    return dict(self.trace, stream={"hits": 0})

                collect.side_effect = simulate
                record.main()
                self.assertEqual(json.loads(output.read_bytes())["compared_sha256"], sha256(content).hexdigest())
                self.assertEqual(store.call_args.kwargs["download_bytes"], 0)
